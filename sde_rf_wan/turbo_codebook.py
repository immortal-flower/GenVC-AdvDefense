"""
turbo_codebook.py — Turbo-DDCM Multi-Atom Thresholding Codebook for Video

Implements Turbo-DDCM (arXiv:2511.06424) adapted for Wan2.1 video latents:
  - Per-step, per-frame Gaussian codebook (K atoms of shape C×H×W)
  - Thresholding: top-M atoms by |⟨z_i, residual⟩| (Eq.13)
  - Signed combination + unit variance normalization (Eq.10)
  - Bitstream: combinatorial rank of M indices + M sign bits per frame/SDE step

The selected indices are an unordered subset.  Ranking that subset among the
``C(K, M)`` possible subsets removes the redundant permutation bits without
changing atom selection or reconstruction quality.

IMPORTANT: Atoms are generated one-at-a-time via randn(D) to ensure the
random sequence is deterministic regardless of batch size. This guarantees
encoder-decoder consistency even across machines with different VRAM.
PyTorch's randn(N, D) produces different sequences for different N due to
internal RNG block alignment — generating per-atom avoids this.
"""

import torch
import math
import struct
from functools import lru_cache
from typing import Tuple, List, Dict
from pathlib import Path


def combinatorial_index_bits(K: int, M: int) -> int:
    """Minimum fixed-width bits needed for an unordered M-subset of K."""
    if K < 0 or M < 0 or M > K:
        raise ValueError(f"Expected 0 <= M <= K, got K={K}, M={M}")
    combinations = math.comb(K, M)
    return (combinations - 1).bit_length()


def rank_combination(indices: List[int], K: int) -> int:
    """Rank a sorted subset using the colex combinatorial number system."""
    if indices != sorted(indices) or len(set(indices)) != len(indices):
        raise ValueError("Combination indices must be strictly increasing")
    if indices and (indices[0] < 0 or indices[-1] >= K):
        raise ValueError(f"Combination index outside [0, {K})")
    return sum(math.comb(value, order) for order, value in enumerate(indices, 1))


@lru_cache(maxsize=65536)
def _cached_binomial(value: int, order: int) -> int:
    return math.comb(value, order)


def unrank_combination(rank: int, K: int, M: int) -> List[int]:
    """Inverse of :func:`rank_combination` for an M-subset of ``range(K)``."""
    # Cache only the operating range used by GVCC. Larger inputs can have
    # substantially bigger integers, so avoid retaining them across streams.
    binomial = _cached_binomial if K <= 16384 and M <= 128 else math.comb
    total = binomial(K, M)
    if rank < 0 or rank >= total:
        raise ValueError(f"Combination rank {rank} outside [0, {total})")
    result = [0] * M
    upper = K
    remainder = rank
    for order in range(M, 0, -1):
        # C(order - 1, order) = 0, so there is always a feasible candidate.
        lo, hi = order, upper - 1
        selected_value = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            value = binomial(mid, order)
            if value <= remainder:
                selected_value = value
                lo = mid + 1
            else:
                hi = mid - 1
        result[order - 1] = hi
        remainder -= selected_value
        upper = hi
    return result


class TurboPerFrameCodebook:
    """Multi-atom thresholding codebook for per-frame video latents.

    At each SDE step, for each temporal frame:
      1. Generate K i.i.d. Gaussian atoms (deterministic via seed)
      2. Compute inner products with residual r = x₀ − x̂₀|t
      3. Select top-M by |inner product| (Eq.13)
      4. Combine with sign(ip) coefficients, normalize to unit std (Eq.10)
    """

    def __init__(
        self,
        K: int = 16384,
        M: int = 32,
        frame_shape: Tuple[int, ...] = (16, 60, 104),
        seed: int = 42,
        device: torch.device = torch.device("cuda"),
        gen_batch: int = 0,  # 0 = auto-tune based on D and available VRAM
    ):
        self.K = K
        self.M = M
        assert M <= K, f"M ({M}) must be <= K ({K})"
        self.frame_shape = frame_shape
        self.D = math.prod(frame_shape)
        self.seed = seed
        self.device = device

        # gen_batch controls how many atoms are held in memory simultaneously
        # for the batched inner product computation. Does NOT affect the
        # random sequence (atoms are always generated one at a time).
        if gen_batch <= 0:
            mem_budget = 64 * 1024 * 1024  # 64 MB — safe for 720p + 14B model
            atom_bytes = self.D * 4  # float32
            self.gen_batch = max(32, min(512, mem_budget // atom_bytes))
        else:
            self.gen_batch = gen_batch

        self.bits_per_index = math.ceil(math.log2(K)) if K > 1 else 1
        self.bits_per_frame_step = combinatorial_index_bits(K, M) + M

    def _sf_seed(self, step: int, frame: int) -> int:
        """Deterministic seed for (step, frame) pair."""
        return self.seed * 100003 + step * 10007 + frame

    def _generate_atoms_batch(
        self, gen: torch.Generator, count: int
    ) -> torch.Tensor:
        """Generate `count` atoms one-at-a-time for RNG portability.

        Each atom is generated via randn(D) — the sequence is identical
        regardless of how many atoms are batched for inner products later.

        Returns: (count, D) tensor of atoms.
        """
        atoms = torch.empty(count, self.D, device=self.device)
        for i in range(count):
            atoms[i] = torch.randn(self.D, generator=gen, device=self.device)
        return atoms

    def select_atoms(
        self,
        residual: torch.Tensor,
        step_idx: int,
        frame_idx: int,
        M_override: int = None,
    ) -> Tuple[List[int], List[int], torch.Tensor]:
        """Turbo-DDCM Eq.13: select top-M atoms by |⟨z_i, r⟩|.

        Args:
            residual: (C, H, W) residual = x₀ − x̂₀|t for one temporal frame
            step_idx: SDE step index (0-based, only counting SDE steps)
            frame_idx: temporal frame index in latent
            M_override: use this M instead of self.M (for frame-adaptive allocation)

        Returns:
            indices: sorted list of M atom indices in [0, K)
            signs: list of M signs (+1 or −1)
            combined: (C, H, W) unit-variance combined noise
        """
        M = M_override if M_override is not None else self.M
        r = residual.detach().contiguous().reshape(-1).to(self.device)
        seed_sf = self._sf_seed(step_idx, frame_idx)

        # --- Pass 1: compute all K inner products ---
        gen = torch.Generator(device=self.device).manual_seed(seed_sf)
        all_ips = torch.empty(self.K, device=self.device)

        for b0 in range(0, self.K, self.gen_batch):
            bc = min(self.gen_batch, self.K - b0)
            atoms = self._generate_atoms_batch(gen, bc)
            all_ips[b0:b0 + bc] = atoms @ r
            del atoms

        # Top-M by absolute inner product
        _, top_idx = all_ips.abs().topk(M)
        top_idx_sorted = top_idx.sort().values
        signs_t = torch.sign(all_ips[top_idx_sorted])
        signs_t[signs_t == 0] = 1.0

        idx_list = top_idx_sorted.cpu().tolist()
        sign_list = signs_t.cpu().int().tolist()

        # --- Pass 2: regenerate selected atoms and combine ---
        combined = self._regenerate_and_combine(seed_sf, idx_list, signs_t)
        return idx_list, sign_list, combined

    def reconstruct(
        self,
        indices: List[int],
        signs: List[int],
        step_idx: int,
        frame_idx: int,
    ) -> torch.Tensor:
        """Reconstruct combined noise from indices + signs (decoder side).

        Returns: (C, H, W) unit-variance combined noise.
        """
        seed_sf = self._sf_seed(step_idx, frame_idx)
        signs_t = torch.tensor(signs, device=self.device, dtype=torch.float32)
        return self._regenerate_and_combine(seed_sf, indices, signs_t)

    def _regenerate_and_combine(
        self,
        seed_sf: int,
        indices: List[int],
        signs_t: torch.Tensor,
    ) -> torch.Tensor:
        """Regenerate selected atoms from seed, combine with signs, normalize."""
        stacked = self.regenerate_selected_atoms_from_seed(seed_sf, indices)
        combined = (signs_t.unsqueeze(1) * stacked).sum(0)    # (D,)

        # Normalize to unit variance (Eq.10)
        std = combined.std()
        if std > 1e-8:
            combined = combined / std

        return combined.view(self.frame_shape)

    def regenerate_selected_atoms(
        self,
        indices: List[int],
        step_idx: int,
        frame_idx: int,
    ) -> torch.Tensor:
        """Return selected raw atoms in bitstream order as an ``(M,D)`` tensor.

        This is primarily useful for robustness analysis: a receiver or
        white-box channel attacker can regenerate these public pseudo-random
        atoms from the transmitted indices and shared seed without knowing the
        original video or running the Wan model.
        """
        return self.regenerate_selected_atoms_from_seed(
            self._sf_seed(step_idx, frame_idx), indices)

    def regenerate_selected_atoms_from_seed(
        self,
        seed_sf: int,
        indices: List[int],
    ) -> torch.Tensor:
        """Regenerate raw Gaussian atoms for known indices and a derived seed."""
        gen = torch.Generator(device=self.device).manual_seed(seed_sf)
        target = set(indices)
        found: Dict[int, torch.Tensor] = {}
        for gi in range(self.K):
            atom = torch.randn(self.D, generator=gen, device=self.device)
            if gi in target:
                found[gi] = atom
            del atom
            if len(found) >= len(indices):
                break
        return torch.stack([found[i] for i in indices])


# ==================================================================
# Bitstream I/O for Turbo-DDCM
# ==================================================================

def _format_bits(value, width):
    return format(value, f"0{width}b") if width else ""


def _compact_indices(indices, K, rice):
    width = (K - 1).bit_length()
    if any(not 0 <= i < K for i in indices):
        raise ValueError("Invalid index")
    if rice:
        gaps = [i - prev - 1 for prev, i in zip([-1] + indices, indices)]
        if any(g < 0 for g in gaps):
            raise ValueError("Rice gaps require increasing indices")
        k = min(range(width + 1), key=lambda b: sum((g >> b) + 1 + b for g in gaps))
        bits = _format_bits(k, 8) + "".join(
            "0" * (g >> k) + "1" + _format_bits(g % (1 << k), k) for g in gaps)
    else:
        bits = "".join(_format_bits(i, width) for i in indices)
    padded = bits + "0" * (-len(bits) % 8)
    return int(padded or "0", 2).to_bytes(len(padded) // 8, "big")


def _read_compact(raw, offset, count, K, rice):
    width = (K - 1).bit_length()
    pos = offset * 8

    def take(n):
        nonlocal pos
        value = 0
        for _ in range(n):
            value = (value << 1) | ((raw[pos // 8] >> (7 - pos % 8)) & 1)
            pos += 1
        return value

    k = take(8) if rice else width
    if k > width:
        raise ValueError("Invalid Rice parameter")
    indices = []
    prev = -1
    for _ in range(count):
        quotient = 0
        if rice:
            while take(1) == 0:
                quotient += 1
        i = take(k)
        if rice:
            i += prev + 1 + (quotient << k)
        if i >= K:
            raise ValueError("Invalid decoded index")
        indices.append(i)
        prev = i
    return indices, (pos + 7) // 8


class TurboBitstream:
    """Binary I/O for Turbo-DDCM multi-atom indices + signs.

    ``TDC2`` stores each sorted index set as one combinatorial rank. ``TDCM``
    (the original fixed-width per-index format) remains readable.
    """

    @staticmethod
    def save(
        filepath: str,
        step_data: List[List[Tuple[List[int], List[int]]]],
        K: int, M: int,
        num_sde_steps: int, num_ddim_steps: int,
        num_latent_frames: int, seed: int,
        frame_shape: Tuple[int, ...],
        prompt: str = "",
        num_frames: int = 81, height: int = 480, width: int = 832,
        index_coding: str = "combinatorial",
    ):
        """Save compressed Turbo-DDCM bitstream.

        Args:
            step_data: [sde_step][frame] = (indices, signs)
        """
        formats = {"combinatorial": b"TDC2", "fixed-width": b"TDCM",
                   "packed": b"TDCP", "rice": b"TDCR"}
        if index_coding not in formats:
            raise ValueError("Unsupported index coding")
        data = bytearray(formats[index_coding])
        prompt_b = prompt.encode("utf-8")

        # Header: 10 uint32 values
        data.extend(struct.pack("<10I",
            K, M, num_sde_steps, num_ddim_steps,
            num_latent_frames, seed, len(frame_shape),
            num_frames, height, width))
        data.extend(struct.pack("<I", len(prompt_b)))
        for d in frame_shape:
            data.extend(struct.pack("<I", d))
        data.extend(prompt_b)

        # Data: combination rank + sign bits per frame per step
        # Each frame entry stores its own M_actual (uint16) to support M_tail
        for step in step_data:
            for indices, signs in step:
                m_actual = len(indices)
                if len(signs) != m_actual:
                    raise ValueError("Each selected index must have one sign")
                data.extend(struct.pack("<H", m_actual))
                if index_coding == "combinatorial":
                    rank = rank_combination(indices, K)
                    rank_bytes = (combinatorial_index_bits(K, m_actual) + 7) // 8
                    data.extend(rank.to_bytes(rank_bytes, "little"))
                elif index_coding in ("packed", "rice"):
                    data.extend(_compact_indices(list(map(int, indices)), K, index_coding == "rice"))
                else:
                    for index in indices:
                        if not 0 <= index < K:
                            raise ValueError("Index outside codebook")
                        data.extend(struct.pack("<H" if K <= 65536 else "<I", index))
                sb = bytearray((m_actual + 7) // 8)
                for j, s in enumerate(signs):
                    if s > 0:
                        sb[j // 8] |= (1 << (j % 8))
                data.extend(sb)

        Path(filepath).write_bytes(bytes(data))
        print(f"Turbo-DDCM: {len(data)} bytes -> {filepath}")

    @staticmethod
    def load(filepath: str) -> dict:
        """Load Turbo-DDCM bitstream."""
        raw = Path(filepath).read_bytes()
        magic = raw[:4]
        formats = {b"TDCM": "fixed-width", b"TDC2": "combinatorial",
                   b"TDCP": "packed", b"TDCR": "rice"}
        if magic not in formats:
            raise ValueError(f"Invalid magic: {magic!r}")
        off = 4

        vals = struct.unpack_from("<10I", raw, off)
        K, M, n_sde, n_ddim, n_lat, seed, ndim, n_fr, h, w = vals
        off += 40

        plen = struct.unpack_from("<I", raw, off)[0]
        off += 4

        shape = []
        for _ in range(ndim):
            shape.append(struct.unpack_from("<I", raw, off)[0])
            off += 4

        prompt = raw[off:off + plen].decode("utf-8")
        off += plen

        idx_fmt = "<H" if K <= 65536 else "<I"
        idx_sz = struct.calcsize(idx_fmt)

        step_data = []
        for _ in range(n_sde):
            frame_data = []
            for _ in range(n_lat):
                m_actual = struct.unpack_from("<H", raw, off)[0]
                off += 2
                if magic == b"TDC2":
                    rank_bytes = (combinatorial_index_bits(K, m_actual) + 7) // 8
                    if off + rank_bytes > len(raw):
                        raise ValueError("Truncated combinatorial index rank")
                    rank = int.from_bytes(raw[off:off + rank_bytes], "little")
                    off += rank_bytes
                    indices = unrank_combination(rank, K, m_actual)
                elif magic in (b"TDCP", b"TDCR"):
                    indices, off = _read_compact(raw, off, m_actual, K, magic == b"TDCR")
                else:
                    indices = []
                    for _ in range(m_actual):
                        indices.append(struct.unpack_from(idx_fmt, raw, off)[0])
                        off += idx_sz
                sign_bytes_len = (m_actual + 7) // 8
                sr = raw[off:off + sign_bytes_len]
                if len(sr) != sign_bytes_len:
                    raise ValueError("Truncated sign payload")
                off += sign_bytes_len
                signs = []
                for j in range(m_actual):
                    bit = (sr[j // 8] >> (j % 8)) & 1
                    signs.append(1 if bit else -1)
                frame_data.append((indices, signs))
            step_data.append(frame_data)

        if off != len(raw):
            raise ValueError(f"Unexpected {len(raw) - off} trailing bytes")

        return dict(
            K=K, M=M,
            num_sde_steps=n_sde, num_ddim_steps=n_ddim,
            num_latent_frames=n_lat, seed=seed,
            frame_shape=tuple(shape), prompt=prompt,
            num_frames=n_fr, height=h, width=w,
            step_data=step_data,
            index_coding=formats[magic],
        )

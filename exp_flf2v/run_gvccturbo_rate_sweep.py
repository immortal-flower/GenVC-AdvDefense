"""Run UVG experiments with the upstream GVCCTurbo pipeline and compare serializers."""

import argparse
import csv
import importlib.util
import io
import json
import runpy
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ("Beauty", "Bosphorus", "HoneyBee", "Jockey", "ReadySteadyGo", "ShakeNDry", "YachtRide")
FORMATS = ("fixed-width", "rice", "tdc3")


def chunked_rope(x, grid_sizes, freqs):
    import torch

    heads, pairs = x.size(2), x.size(3) // 2
    axis = pairs // 3
    temporal, vertical, horizontal = freqs.split([pairs - 2 * axis, axis, axis], dim=1)
    output = torch.empty_like(x, dtype=torch.float32)
    for i, (frames, height, width) in enumerate(grid_sizes.tolist()):
        length = frames * height * width
        for start in range(0, length, 512):
            stop = min(start + 512, length)
            positions = torch.arange(start, stop, device=freqs.device)
            phase = torch.cat((temporal[positions // (height * width)],
                               vertical[positions // width % height],
                               horizontal[positions % width]), dim=-1)
            values = x[i, start:stop].double().reshape(stop - start, heads, pairs, 2)
            rotated = torch.view_as_complex(values) * phase[:, None, :]
            output[i, start:stop].copy_(torch.view_as_real(rotated).flatten(2))
        output[i, length:].copy_(x[i, length:])
    return output


def chunk_ffn(transformer):
    for block in transformer.blocks:
        ffn = block.ffn
        original = ffn.forward

        def forward(x, original=original):
            first = original(x[:, :512])
            output = first.new_empty((first.size(0), x.size(1), first.size(2)))
            output[:, :512].copy_(first)
            for start in range(512, x.size(1), 512):
                output[:, start:start + 512].copy_(original(x[:, start:start + 512]))
            return output

        ffn.forward = forward


def load_codec(path, name):
    spec = importlib.util.spec_from_file_location(name, path / "sde_rf_wan/turbo_codebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TurboBitstream


def run_child(upstream, runner, arguments):
    sys.path.insert(0, str(upstream))
    from sde_rf_wan import turbo_pipeline

    original = turbo_pipeline.TurboDDCMWanPipeline

    class CachedPipeline(original):
        def __init__(self, *args, **kwargs):
            kwargs.update(model_call_skip="x0_cache", model_call_period=2, coding="raw")
            super().__init__(*args, **kwargs)

    # Reuse the existing experiment protocol and I2V dual-GPU placement.
    turbo_pipeline.TurboDDCMWanPipeline = CachedPipeline
    if runner.name == "run_flf2v_experiment.py":
        from sde_rf_wan import wan_flf2v_wrapper

        high_resolution = arguments[arguments.index("--height") + 1] == "1088"
        if high_resolution:
            import torch
            from wan.modules import model as wan_model

            wan_model.rope_apply = torch.amp.autocast("cuda", enabled=False)(chunked_rope)

        load_helpers = runpy.run_path(str(ROOT / "exp_i2v/run_uvg_chained_gop.py"))
        dispatch = load_helpers["prepare_dual_gpu_inference"]
        original_wrapper = wan_flf2v_wrapper.WanFLF2VWrapper

        class DualGPUFLF2VWrapper(original_wrapper):
            def load(self, device, dtype, **kwargs):
                super().load("cpu", dtype, **kwargs)
                if high_resolution:
                    chunk_ffn(self.model)
                dispatch(self, balanced=high_resolution)

        wan_flf2v_wrapper.WanFLF2VWrapper = DualGPUFLF2VWrapper
    sys.argv = [str(runner), *arguments]
    runpy.run_path(str(runner), run_name="__main__")


def signed_steps(data):
    return [[sorted(zip(indices, signs)) for indices, signs in step]
            for step in data["step_data"]]


def compare(source, destination, upstream, legacy, formats):
    fields = upstream.loads(source.read_bytes())
    fields.pop("coding")
    expected = signed_steps(fields)
    sorted_fields = dict(fields, step_data=[
        [([index for index, _ in pairs], [sign for _, sign in pairs]) for pairs in step]
        for step in expected
    ])
    destination.mkdir()
    row = {}
    for mode in formats:
        path = destination / f"{mode}.tdcm"
        encode_times, decode_times = [], []
        for trial in range(6):
            start = perf_counter()
            if mode == "tdc3":
                path.write_bytes(upstream.dumps(**fields, coding="enumerative"))
            else:
                with redirect_stdout(io.StringIO()):
                    legacy.save(str(path), **sorted_fields, index_coding=mode)
            packed = perf_counter()
            decoded = (upstream if mode == "tdc3" else legacy).load(str(path))
            end = perf_counter()
            if (signed_steps(decoded) != expected or any(
                    decoded[key] != value for key, value in fields.items() if key != "step_data")):
                raise ValueError(f"Round trip differs: {path}")
            if trial:
                encode_times.append((packed - start) * 1000)
                decode_times.append((end - packed) * 1000)
        row[f"{mode}_bytes"] = path.stat().st_size
        row[f"{mode}_pack_ms"] = median(encode_times)
        row[f"{mode}_unpack_ms"] = median(decode_times)
    return row


def run_point(args, mode, m, upstream, legacy):
    i2v = mode == "i2v"
    flf2v = mode == "flf2v"
    formats = ("fixed-width", "tdc3") if flf2v else FORMATS
    if flf2v:
        width, height = (1920, 1088) if m == 80 else (1280, 720)
        runner = args.upstream / "experiments/flf2v/run_flf2v_experiment.py"
        model = args.lab_root / "exp_flf2v/Wan2.1-FLF2V-14B-720P"
    elif i2v:
        width, height = 1280, 720
        runner = ROOT / "exp_i2v/run_uvg_chained_gop.py"
        model = args.lab_root / "exp_i2v/Wan2.1-I2V-14B-720P"
    else:
        width, height = 832, 480
        runner = ROOT / "exp_t2v/run_t2v_experiment.py"
        model = args.lab_root / "exp_t2v/Wan2.1-T2V-1.3B-Diffusers"
    if not model.is_dir():
        raise FileNotFoundError(model)
    dest = args.output / mode / f"M{m}"
    dest.mkdir(parents=True, exist_ok=True)
    config = dict(mode=mode, m=m, width=width, height=height, gops=args.gops,
                  sequences=list(args.sequences), upstream_commit=args.upstream_commit,
                  checkpoint=str(model), data=str(args.data), cache_period=2)
    if flf2v:
        config["formats"] = list(formats)
    for attempt in sorted(dest.glob("run_*")):
        receipt = attempt / "complete.json"
        if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8"))["config"] == config:
            print(f"Reusing {attempt}", flush=True)
            return attempt

    attempt = dest / f"run_{uuid4().hex[:12]}"
    raw = attempt / "raw"
    raw.mkdir(parents=True)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "_child",
               str(args.upstream), str(runner),
               "--wan_ckpt", str(model), "--data_dir", str(args.data), "--output_dir", str(raw),
               "--num_frames_per_gop" if i2v or flf2v else "--num_frames", "33",
               "--num_gops", str(args.gops), "--width", str(width), "--height", str(height),
               "--M", str(m), "--K", "16384", "--steps", "20", "--ddim_tail", "3",
               "--g_scale", "3.0", "--seed", "42", "--sequences", *args.sequences]
    if flf2v:
        command += ["--ref_codec", "compressai", "--ref_quality", "4",
                    "--model_call_skip", "x0_cache", "--model_call_period", "2"]
    elif i2v:
        command += ["--M_tail", "128", "--tail_latent_frames", "2", "--tail_residual_bits", "8", "--dual_gpu"]
    else:
        command += ["--flow_shift", "3.0", "--guidance_scale", "1.0", "--overlap", "0"]
    (attempt / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    print(f"{mode} M={m}: {attempt / 'run.log'}", flush=True)
    with (attempt / "run.log").open("w", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=args.upstream, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"Runner exited with status {process.returncode}: {attempt}")

    rows = []
    for seq in args.sequences:
        for gop in range(args.gops):
            folder = raw / seq / f"gop{gop}"
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            frames = metrics["gop_unique_frames"] if flf2v else 33
            row = dict(sequence=seq, gop=gop, pixels=width * height * frames)
            row.update({key: metrics[key] for key in ("PSNR_dB", "LPIPS", "MS_SSIM")})
            row["side_bytes"] = (metrics["boundary_bytes"] if flf2v else
                                 metrics["ref_bytes"] + metrics.get("tail_residual_bytes", 0))
            if i2v and row["side_bytes"] <= 0:
                raise ValueError(f"Missing I2V residual byte count: {folder}")
            row.update(compare(folder / "codebook.tdcm", folder / "rate_comparison",
                               upstream, legacy, formats))
            rows.append(row)
    with (attempt / "per_gop.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pixels = sum(row["pixels"] for row in rows)
    side = sum(row["side_bytes"] for row in rows)
    report = dict(config=config, gops=len(rows), signed_sets_verified=True,
                  total_bpp={mode: 8 * (side + sum(row[f"{mode}_bytes"] for row in rows)) / pixels
                             for mode in formats})
    pending = attempt / "complete.tmp"
    pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pending.replace(attempt / "complete.json")
    return attempt


def main():
    if sys.argv[1:2] == ["_child"]:
        run_child(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("upstream", "lab-root", "data", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=("i2v", "t2v", "flf2v"), default=("t2v", "i2v"))
    parser.add_argument("--m", nargs="+", type=int, choices=(32, 64, 80, 98, 128), default=(32, 64, 98, 128))
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=SEQUENCES)
    parser.add_argument("--gops", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if 80 in args.m and any(mode != "flf2v" for mode in args.modes):
        parser.error("M=80 is reserved for the FLF2V 1920x1088 point")
    for name in ("upstream", "lab_root", "data", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.upstream_commit = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    upstream = load_codec(args.upstream, "upstream_turbo_codec")
    legacy = load_codec(ROOT, "legacy_turbo_codec")
    for mode in args.modes:
        for m in args.m:
            attempt = run_point(args, mode, m, upstream, legacy)
            print((attempt / "complete.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()

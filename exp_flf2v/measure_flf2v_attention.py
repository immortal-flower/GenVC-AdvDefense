"""Read-only diagnostics for normal FLF2V decoding (no input optimization).

Run with the usual run_flf2v_experiment.py arguments, plus --diagnostic-out.
The JSON records each decode in order; use one sequence and one GOP per run
when comparing two saved codebooks or conditioning configurations.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch


@torch.no_grad()
def mean_logit(q, k):
    # [B, tokens, heads, dim]. Factorize the full Cartesian mean; do not
    # allocate the quadratic attention matrix or retain autograd state.
    a = q.detach().mean(dim=1, dtype=torch.float32)
    b = k.detach().mean(dim=1, dtype=torch.float32)
    return float(((a * b).sum(dim=-1) / math.sqrt(q.shape[-1])).mean().item())


@torch.no_grad()
def rms(x):
    return float((torch.linalg.vector_norm(x.detach(), dtype=torch.float32)
                  / math.sqrt(x.numel())).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--diagnostic-out", required=True, type=Path)
    parser.add_argument("--diagnostic-y-out", type=Path, help="Optionally archive the measured condition tensor for offline comparison; one decode only")
    args, rest = parser.parse_known_args()
    if args.diagnostic_out.exists():
        parser.error("diagnostic output already exists")
    if args.diagnostic_y_out and (args.diagnostic_y_out.suffix != ".npy" or args.diagnostic_y_out.exists()):
        parser.error("y archive must be a new .npy path")

    # Import runner first, so its normal module path setup is performed.
    import run_flf2v_experiment as runner
    import wan.modules.model as wan_model

    original_decode = runner.flf2v_decode
    original_attention = wan_model.flash_attention
    reports = []

    def measured_decode(pipe, model, step_data, flf2v_cond, *a, **kw):
        if args.diagnostic_y_out and reports:
            raise RuntimeError("Use one GOP per run when archiving y")
        observations = []

        def observe(*inputs, **options):
            q = options.get("q", inputs[0] if len(inputs) > 0 else None)
            k = options.get("k", inputs[1] if len(inputs) > 1 else None)
            result = original_attention(*inputs, **options)
            # The FLF2V Wan model passes window_size explicitly for
            # self-attention and 2*257 keys for its image cross-attention.
            # Ignore text cross-attention and any unrecognized layouts.
            if q is not None and k is not None and q.ndim == k.ndim == 4:
                if "window_size" in options and q.shape[1] == k.shape[1]:
                    observations.append({"kind": "self", "mean_logit": mean_logit(q, k)})
                elif k.shape[1] == 514 and options.get("k_lens") is None:
                    observations.append({
                        "kind": "image",
                        "mean_logit": mean_logit(q, k),
                        "first_mean_logit": mean_logit(q, k[:, :257]),
                        "last_mean_logit": mean_logit(q, k[:, 257:]),
                        "output_rms": rms(result),
                    })
            return result

        # Diagnostics only, no changed attention weights, no gradients.
        y = flf2v_cond["y"]
        clip = flf2v_cond["clip_fea"]
        entry = {
            "decode_index": len(reports),
            "y_shape": list(y.shape),
            "y_latent_rms": rms(y[4:]),
            "clip_shape": list(clip.shape),
            "clip_rms": rms(clip),
        }
        wan_model.flash_attention = observe
        try:
            result = original_decode(pipe, model, step_data, flf2v_cond, *a, **kw)
        finally:
            wan_model.flash_attention = original_attention
        entry["observations"] = observations
        entry["self_calls"] = sum(v["kind"] == "self" for v in observations)
        entry["image_calls"] = sum(v["kind"] == "image" for v in observations)
        if not entry["self_calls"] or not entry["image_calls"]:
            raise RuntimeError("Unrecognized attention layout; diagnostic incomplete")
        for kind, fields in (
            ("self", ("mean_logit",)),
            ("image", ("mean_logit", "first_mean_logit", "last_mean_logit", "output_rms")),
        ):
            subset = [v for v in observations if v["kind"] == kind]
            entry[kind + "_mean"] = {
                f: sum(v[f] for v in subset) / len(subset) for f in fields
            }
        reports.append(entry)
        if args.diagnostic_y_out:
            import numpy as np
            args.diagnostic_y_out.parent.mkdir(parents=True, exist_ok=True)
            with args.diagnostic_y_out.open("xb") as f:
                np.save(f, y.detach().float().cpu().numpy(), allow_pickle=False)
        args.diagnostic_out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.diagnostic_out.with_suffix(".tmp.json")
        temp.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        temp.replace(args.diagnostic_out)
        return result

    runner.flf2v_decode = measured_decode
    sys.argv = [sys.argv[0], *rest]
    try:
        runner.main()
    finally:
        runner.flf2v_decode = original_decode


if __name__ == "__main__":
    main()

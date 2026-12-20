"""Batch the existing frozen-Wan, pixel-gradient boundary optimizer by GOP.

This executes real input-PGD, but its objective is velocity displacement;
it is NOT an implementation of I2V-DETACH's attention losses.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--wan-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gops", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--epsilon", type=float, default=4)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--gpu0-memory", default="20GiB")
    p.add_argument("--gpu1-memory", default="20GiB")
    a = p.parse_args()
    if not a.data.is_file() or not a.wan_ckpt.is_dir():
        p.error("Source YUV or Wan checkpoint missing")
    if a.output_dir.exists() or not a.gops or len(set(a.gops)) != len(a.gops) or min(a.gops) < 0:
        p.error("Choose a new output directory and distinct nonnegative GOPs")
    a.output_dir.mkdir(parents=True)
    source = Path(__file__).with_name("generate_wan_boundary_pgd.py")
    for g in a.gops:
        out = a.output_dir / f"gop{g}.npz"
        command = [
            sys.executable, "-u", str(source), "--data", str(a.data),
            "--wan_ckpt", str(a.wan_ckpt), "--output", str(out),
            "--start_gop", str(g), "--steps", str(a.steps),
            "--epsilon", str(a.epsilon), "--alpha", str(a.alpha),
            "--gpu0_memory", a.gpu0_memory, "--gpu1_memory", a.gpu1_memory,
        ]
        subprocess.run(command, check=True)
        report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        if report.get("status") != "completed" or not out.is_file():
            raise RuntimeError(f"GOP {g} did not produce a completed perturbation")
    print(f"Completed {len(a.gops)} GOP input candidates: {a.output_dir}")


if __name__ == "__main__":
    main()

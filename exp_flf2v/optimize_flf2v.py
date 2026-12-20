"""Batch the existing frozen-Wan, pixel-gradient boundary optimizer by GOP.

Runs the two-term FLF2V attention loss and its three-term y-preserving
extension on the same GOPs and seed. No native codec is run in this stage.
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
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--objectives", nargs="+", choices=["two", "three", "velocity"],
                   default=["two", "three"])
    p.add_argument("--gpu0-memory", default="20GiB")
    p.add_argument("--gpu1-memory", default="20GiB")
    a = p.parse_args()
    if not a.data.is_file() or not a.wan_ckpt.is_dir():
        p.error("Source YUV or Wan checkpoint missing")
    if a.output_dir.exists() or not a.gops or len(set(a.gops)) != len(a.gops) or min(a.gops) < 0:
        p.error("Choose a new output directory and distinct nonnegative GOPs")
    if len(set(a.objectives)) != len(a.objectives) or a.beta < 0:
        p.error("Objectives must be distinct and beta nonnegative")
    a.output_dir.mkdir(parents=True)
    source = Path(__file__).with_name("generate_wan_boundary_pgd.py")
    for g in a.gops:
      for objective in a.objectives:
        out = a.output_dir / objective / f"gop{g}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-u", str(source), "--data", str(a.data),
            "--wan_ckpt", str(a.wan_ckpt), "--output", str(out),
            "--start_gop", str(g), "--steps", str(a.steps),
            "--epsilon", str(a.epsilon), "--alpha", str(a.alpha),
            "--objective", objective, "--beta", str(a.beta),
            "--gpu0_memory", a.gpu0_memory, "--gpu1_memory", a.gpu1_memory,
        ]
        subprocess.run(command, check=True)
        report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        if report.get("status") != "completed" or not out.is_file():
            raise RuntimeError(f"GOP {g} did not produce a completed perturbation")
    print(f"Completed {len(a.gops)*len(a.objectives)} GOP input candidates: {a.output_dir}")


if __name__ == "__main__":
    main()

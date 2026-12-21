"""Run the UVG I2V M sweep, reusing complete three-GOP chains and retaining raw artifacts."""

import argparse
import json
import os
import subprocess
import sys
from uuid import uuid4
from pathlib import Path

from run_cross_mode_rice import FORMATS, UVG_ORDER, compare_gop, sha256, summarize, write_json
from sde_rf_wan.turbo_codebook import TurboBitstream


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = [(seq, g) for seq in UVG_ORDER for g in range(3)]


def archived_job(root, seq, g, m):
    folder = root / seq / f"gop{g}"
    stream = folder / "codebook.tdcm"
    metrics = folder / "metrics.json"
    if not (metrics.is_file() and stream.is_file()):
        return None
    report = json.loads(metrics.read_text(encoding="utf-8"))
    data = TurboBitstream.load(str(stream))
    expected = dict(width=1280, height=720, K=16384, M=m, num_frames=33,
                    num_sde_steps=17, num_ddim_steps=3, seed=42)
    if any(data[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected stream configuration: {stream}")
    if (report["sequence"], report["gop"]) != (seq, g) or any(
            report.get(key) is None for key in ("PSNR_dB", "LPIPS")):
        raise ValueError(f"Invalid GOP metrics: {metrics}")
    ref = "GT[0] (free)" if g == 0 else f"AR(decoded_last[GOP{g-1}])"
    if (report["ref_source"] != ref or report["ref_bytes"] != 0
            or report["tail_residual_bytes"] <= 0):
        raise ValueError(f"Unexpected I2V side information: {metrics}")
    if len(data["step_data"]) != 17 or any(
            [len(indices) for indices, signs in step] != [m] * 7 + [128, 128]
            for step in data["step_data"]):
        raise ValueError(f"Unexpected per-frame index counts: {stream}")
    return seq, folder.name, stream, metrics, report


def run_setting(args, m):
    dest = args.out / f"M{m}"
    dest.mkdir(parents=True, exist_ok=True)
    roots = [args.baseline] if m == 64 else sorted(dest.glob("raw_*"))
    jobs = {}

    def collect(root):
        # The next reference depends on the preceding decoded GOP.
        for seq in UVG_ORDER:
            if (seq, 0) in jobs:
                continue
            try:
                chain = [archived_job(root, seq, g, m) for g in range(3)]
            except json.JSONDecodeError as exc:
                if m == 64:
                    raise
                print(f"Skipping incomplete metrics for {seq} in {root}: {exc}", flush=True)
                continue
            if all(chain):
                jobs.update({(seq, g): job for g, job in enumerate(chain)})

    for root in roots:
        collect(root)
    missing = [seq for seq in UVG_ORDER if any((seq, g) not in jobs for g in range(3))]
    if missing:
        if m == 64:
            raise ValueError(f"Incomplete M64 archive: {missing}")
        raw = dest / f"raw_{uuid4().hex}"
        raw.mkdir()
        command = [sys.executable, "-u", str(ROOT / "exp_i2v/run_uvg_chained_gop.py"),
                   "--wan_ckpt", str(args.checkpoint), "--data_dir", str(args.data),
                   "--output_dir", str(raw), "--num_frames_per_gop", "33", "--num_gops", "3",
                   "--height", "720", "--width", "1280", "--M", str(m), "--K", "16384",
                   "--steps", "20", "--ddim_tail", "3", "--g_scale", "3.0",
                   "--M_tail", "128", "--tail_latent_frames", "2",
                   "--tail_residual_bits", "8", "--seed", "42", "--dual_gpu",
                   "--sequences", *missing]
        write_json(raw / "command.json", command)
        print(f"M={m} running {missing}, log: {raw / 'run.log'}", flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with (raw / "run.log").open("w", encoding="utf-8") as log, subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"I2V exited with {process.returncode}: {raw / 'run.log'}")
        collect(raw)
    if len(jobs) != len(EXPECTED):
        raise ValueError(f"M={m}: got {len(jobs)}/21 GOPs")
    rows = []
    for seq, g in EXPECTED:
        job = jobs[seq, g]
        folder = dest / "comparisons" / seq / f"gop{g}"
        receipt = folder / "comparison.json"
        if receipt.exists():
            row = json.loads(receipt.read_text(encoding="utf-8"))
            if (row["source_sha256"] != sha256(job[2]) or row["metrics_sha256"] != sha256(job[3])
                    or not row["roundtrip_step_data_equal"] or any(
                        sha256(folder / filename) != row["stream_bytes"][mode]["sha256"]
                        for mode, filename in FORMATS.items())):
                raise ValueError(f"Archive changed: {receipt}")
        else:
            staging = folder.with_name(f".{folder.name}-{uuid4().hex}")
            row = compare_gop(job, staging)
            staging.rename(folder)
        rows.append(row)
    overall = summarize(rows)
    write_json(dest / "summary.json", dict(overall=overall, per_sequence={
        seq: summarize([row for row in rows if row["sequence"] == seq]) for seq in UVG_ORDER}))
    print(f"M={m} verified {len(rows)}/21; BPP={overall['BPP']}", flush=True)
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(r"D:\data\UVG"))
    args = parser.parse_args()
    root = args.lab_root.resolve() / "exp_i2v"
    args.data = args.data.resolve()
    args.baseline = root / "results_rate_20261210_223125"
    args.out = root / "rice_sweep_720p_v1"
    args.checkpoint = root / "Wan2.1-I2V-14B-720P"
    for path in (args.baseline, args.data, args.checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)
    print(f"Output: {args.out}", flush=True)
    points = {}
    for m in (64, 32, 98, 128):
        points[m] = run_setting(args, m)
        write_json(args.out / "summary.json", points)
    print(f"Verified 84/84 GOPs: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()

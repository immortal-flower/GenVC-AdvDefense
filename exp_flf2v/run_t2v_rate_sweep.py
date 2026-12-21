"""Run the UVG T2V M sweep, reusing complete GOPs and retaining raw artifacts."""

import argparse
import json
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
    expected = dict(width=832, height=480, K=16384, M=m, num_frames=33,
                    num_sde_steps=17, num_ddim_steps=3, seed=42)
    if any(data[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected stream configuration: {stream}")
    if (report["sequence"], report["gop"]) != (seq, g) or any(
            report.get(key) is None for key in ("PSNR_dB", "LPIPS")):
        raise ValueError(f"Invalid GOP metrics: {metrics}")
    return seq, folder.name, stream, metrics, report


def run_setting(args, m):
    dest = args.out / f"M{m}"
    dest.mkdir(parents=True, exist_ok=True)
    roots = [args.baseline] if m == 64 else sorted(dest.glob("raw_*"))
    jobs = {}

    def collect(root):
        for seq, g in EXPECTED:
            if (seq, g) not in jobs:
                job = archived_job(root, seq, g, m)
                if job:
                    jobs[seq, g] = job

    for root in roots:
        collect(root)
    missing = [seq for seq in UVG_ORDER if any((seq, g) not in jobs for g in range(3))]
    if missing:
        if m == 64:
            raise ValueError(f"Incomplete M64 archive: {missing}")
        raw = dest / f"raw_{len(roots):04d}"
        raw.mkdir()
        command = [sys.executable, "-u", str(ROOT / "exp_t2v/run_t2v_experiment.py"),
                   "--wan_ckpt", str(args.checkpoint), "--data_dir", str(args.data),
                   "--output_dir", str(raw), "--num_frames", "33", "--num_gops", "3",
                   "--height", "480", "--width", "832", "--M", str(m), "--K", "16384",
                   "--steps", "20", "--ddim_tail", "3", "--g_scale", "3.0",
                   "--guidance_scale", "1.0", "--flow_shift", "3.0", "--seed", "42",
                   "--overlap", "0", "--sequences", *missing]
        write_json(raw / "command.json", command)
        print(f"M={m} running {missing}, log: {raw / 'run.log'}", flush=True)
        with (raw / "run.log").open("wb") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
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
            row["gop"] = job[1]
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
    root = args.lab_root.resolve() / "exp_t2v"
    args.data = args.data.resolve()
    args.baseline = root / "results_rate_20261210_223125"
    args.out = root / "rice_sweep_480p_v1"
    args.checkpoint = root / "Wan2.1-T2V-1.3B-Diffusers"
    for path in (args.baseline, args.data, args.checkpoint / "model_index.json"):
        if not path.exists():
            raise FileNotFoundError(path)
    points = {}
    for m in (64, 32, 128, 98):
        points[m] = run_setting(args, m)
        write_json(args.out / "summary.json", points)
    print(f"Verified 84/84 GOPs: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()

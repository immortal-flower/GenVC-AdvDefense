"""Compare fixed-width and combinatorial GVCC streams from archived GOPs.

The source experiment is never modified. The tool loads each archived codebook,
serializes its exact step data in both formats, verifies round trips, and writes
per-GOP receipts plus an aggregate summary to a separate output directory.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sde_rf_wan.turbo_codebook import TurboBitstream


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_source_gops(source_root):
    jobs = []
    for sequence_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
        for gop_dir in sorted(sequence_dir.glob("gop*")):
            if not gop_dir.is_dir():
                continue
            metric_path = gop_dir / "metrics.json"
            stream_path = gop_dir / "codebook.tdcm"
            if metric_path.is_file() and stream_path.is_file():
                metrics = json.loads(metric_path.read_text(encoding="utf-8"))
                jobs.append((sequence_dir.name, gop_dir.name, stream_path, metric_path, metrics))
    if not jobs:
        raise FileNotFoundError(
            f"No sequence/GOP archives containing metrics.json and codebook.tdcm under {source_root}"
        )
    return jobs


def compare_one(mode, sequence, gop, stream_path, metric_path, metrics, output_root, width, height):
    source = TurboBitstream.load(str(stream_path))
    source_step_data = source["step_data"]
    config = {key: value for key, value in source.items() if key != "step_data"}
    config.pop("index_coding", None)

    destination = output_root / sequence / gop
    destination.mkdir(parents=True, exist_ok=True)
    stream_sizes = {}
    for coding, filename in (("fixed-width", "fixed_width.tdcm"),
                             ("combinatorial", "combinatorial.tdc2")):
        path = destination / filename
        TurboBitstream.save(
            str(path), source_step_data,
            config["K"], config["M"], config["num_sde_steps"],
            config["num_ddim_steps"], config["num_latent_frames"],
            config["seed"], config["frame_shape"], config["prompt"],
            config["num_frames"], config["height"], config["width"],
            index_coding=coding,
        )
        decoded = TurboBitstream.load(str(path))
        if decoded["step_data"] != source_step_data:
            raise RuntimeError(f"Step data changed during {coding} round trip: {path}")
        if any(decoded[key] != config[key] for key in config):
            raise RuntimeError(f"Stream metadata changed during {coding} round trip: {path}")
        stream_sizes[coding] = dict(bytes=path.stat().st_size, sha256=sha256(path))

    frames = int(source["num_frames"])
    coded_width = int(source["width"])
    coded_height = int(source["height"])
    if (coded_width, coded_height) != (width, height):
        raise ValueError(
            f"Unexpected resolution in {stream_path}: {coded_width}x{coded_height}, "
            f"expected {width}x{height}"
        )

    side_bytes = int(metrics.get("ref_bytes", 0)) + int(metrics.get("tail_residual_bytes", 0))
    totals = {coding: item["bytes"] + side_bytes for coding, item in stream_sizes.items()}
    row = dict(
        mode=mode,
        sequence=sequence,
        gop=gop,
        source_stream=str(stream_path),
        source_stream_sha256=sha256(stream_path),
        source_metrics_sha256=sha256(metric_path),
        stream_metadata={key: config[key] for key in (
            "K", "M", "num_sde_steps", "num_ddim_steps", "num_latent_frames",
            "seed", "num_frames", "height", "width", "prompt")},
        roundtrip_step_data_equal=True,
        frames=frames,
        pixels=frames * width * height,
        shared_side_information_bytes=side_bytes,
        stream_bytes=stream_sizes,
        total_bytes=totals,
        BPP={coding: 8 * total / (frames * width * height)
             for coding, total in totals.items()},
        saving_percent=100 * (1 - totals["combinatorial"] / totals["fixed-width"]),
        quality={key: metrics[key] for key in ("PSNR_dB", "LPIPS", "MS_SSIM") if key in metrics},
    )
    write_json(destination / "comparison.json", row)
    return row


def aggregate(rows):
    total_bytes = {
        coding: sum(row["total_bytes"][coding] for row in rows)
        for coding in ("fixed-width", "combinatorial")
    }
    total_pixels = sum(row["pixels"] for row in rows)
    result = dict(
        gops=len(rows),
        frames=sum(row["frames"] for row in rows),
        total_bytes=total_bytes,
        BPP={coding: 8 * size / total_pixels for coding, size in total_bytes.items()},
        saving_percent=100 * (1 - total_bytes["combinatorial"] / total_bytes["fixed-width"]),
        mean_gop_PSNR_dB=sum(float(row["quality"].get("PSNR_dB", 0)) for row in rows) / len(rows),
        mean_gop_LPIPS=sum(float(row["quality"].get("LPIPS", 0)) for row in rows) / len(rows),
        all_step_data_roundtrips_equal=all(row["roundtrip_step_data_equal"] for row in rows),
    )
    msssim = [row["quality"].get("MS_SSIM") for row in rows]
    if all(value is not None for value in msssim):
        result["mean_gop_MS_SSIM"] = sum(map(float, msssim)) / len(msssim)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("i2v", "t2v"), required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="Existing experiment output root, containing sequence/gop*/ archives")
    parser.add_argument("--output", type=Path, required=True,
                        help="Separate directory for comparison streams and summaries")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    source_root = args.input.resolve()
    output_root = args.output.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Experiment output directory not found: {source_root}")
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Comparison output must be outside the original experiment archive")

    rows = []
    for sequence, gop, stream, metrics_path, metrics in load_source_gops(source_root):
        row = compare_one(args.mode, sequence, gop, stream, metrics_path, metrics,
                          output_root, args.width, args.height)
        rows.append(row)
        print(f"Verified {args.mode.upper()} {sequence} {gop}: "
              f"fixed={row['total_bytes']['fixed-width']} B, "
              f"comb={row['total_bytes']['combinatorial']} B, "
              f"saving={row['saving_percent']:.2f}%", flush=True)

    by_sequence = {}
    for sequence in sorted({row["sequence"] for row in rows}):
        by_sequence[sequence] = aggregate([row for row in rows if row["sequence"] == sequence])
    summary = dict(
        protocol=dict(mode=args.mode, input=str(source_root), width=args.width, height=args.height,
                      baseline="fixed-width independent indices",
                      proposed="combinatorial rank-coded indices",
                      shared_side_information_included=True,
                      source_archives_unchanged=True),
        overall=aggregate(rows),
        per_sequence=by_sequence,
    )
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()

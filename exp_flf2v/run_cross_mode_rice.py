"""Repack the completed I2V and T2V UVG archives and measure Rice savings."""

import argparse
import contextlib
import io
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compare_i2v_t2v_rates import aggregate, load_source_gops, sha256, write_json
from sde_rf_wan.turbo_codebook import TurboBitstream
from uvg_data import UVG_ORDER


FORMATS = {"fixed-width": "fixed_width.tdcm", "rice": "rice.tdc2",
           "combinatorial": "combinatorial.tdc2"}


def compare_gop(job, output):
    seq, gop, stream, metric_file, metrics = job
    source = TurboBitstream.load(str(stream))
    output.mkdir(parents=True)
    formats = {}
    for coding, filename in FORMATS.items():
        path = output / filename
        expected = dict(source, index_coding=coding)
        timings = []
        with contextlib.redirect_stdout(io.StringIO()):
            for rep in range(6):
                t0 = perf_counter_ns()
                TurboBitstream.save(str(path), **expected)
                t1 = perf_counter_ns()
                restored = TurboBitstream.load(str(path))
                t2 = perf_counter_ns()
                if restored != expected:
                    raise ValueError(f"Round trip differs: {path}")
                if rep:
                    timings.append(dict(pack_ms=(t1-t0)/1e6, unpack_ms=(t2-t1)/1e6))
        formats[coding] = dict(bytes=path.stat().st_size, sha256=sha256(path), timings=timings)
    side = {key: int(metrics.get(key, 0)) for key in ("ref_bytes", "tail_residual_bytes")}
    row = dict(sequence=seq, gop=gop, source_stream=str(stream), source_sha256=sha256(stream),
               metrics_sha256=sha256(metric_file), roundtrip_step_data_equal=True,
               stream_config={key: source[key] for key in ("width", "height", "M", "K", "seed")},
               pixels=source["num_frames"] * source["width"] * source["height"],
               frames=source["num_frames"], side_bytes=side, stream_bytes=formats,
               total_bytes={mode: record["bytes"] + sum(side.values())
                            for mode, record in formats.items()},
               quality={key: metrics[key] for key in ("PSNR_dB", "LPIPS", "MS_SSIM") if key in metrics})
    write_json(output / "comparison.json", row)
    print(f"Verified {output.parent.parent.name} {seq} {gop}", flush=True)
    return row


def summarize(rows):
    result = aggregate(rows)
    codebook = {mode: sum(row["stream_bytes"][mode]["bytes"] for row in rows) for mode in FORMATS}
    total = {mode: sum(row["total_bytes"][mode] for row in rows) for mode in FORMATS}
    pixels = sum(row["pixels"] for row in rows)
    result.update(
        stream_configs=[dict(items) for items in sorted({
            tuple(row["stream_config"].items()) for row in rows
        })],
        serialized_codebook_bytes=codebook, total_bytes=total,
        BPP={mode: 8 * size / pixels for mode, size in total.items()},
        shared_side_bytes={key: sum(row["side_bytes"][key] for row in rows)
                           for key in rows[0]["side_bytes"]},
        codebook_saving_vs_rice_percent=100 * (1 - codebook["combinatorial"] / codebook["rice"]),
        total_saving_vs_rice_percent=100 * (1 - total["combinatorial"] / total["rice"]),
        median_gop_timing_ms={
            mode: {stage: median(median(rep[stage] for rep in row["stream_bytes"][mode]["timings"])
                                 for row in rows)
                   for stage in ("pack_ms", "unpack_ms")}
            for mode in FORMATS
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2v", type=Path, required=True)
    parser.add_argument("--t2v", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    expected = {(seq, f"gop{gop}") for seq in UVG_ORDER for gop in range(3)}
    sources = {}
    for mode in ("i2v", "t2v"):
        archive = getattr(args, mode).resolve()
        if archive == output or archive in output.parents:
            parser.error("Output must be outside both input archives.")
        jobs = load_source_gops(archive)
        actual = {(seq, gop) for seq, gop, *_ in jobs}
        if actual != expected:
            raise ValueError(f"{mode}: missing {sorted(expected - actual)}; "
                             f"unexpected {sorted(actual - expected)}")
        sources[mode] = jobs
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode, jobs in sources.items():
        rows = [compare_gop(job, output / mode / job[0] / job[1]) for job in jobs]
        results[mode] = summarize(rows)
        write_json(output / mode / "summary.json", results[mode])
    write_json(output / "summary.json", dict(
        inputs={mode: str(getattr(args, mode).resolve()) for mode in sources},
        timing=dict(warmups=1, measured=5, includes_file_io=True), **results))
    print(f"Summary: {output / 'summary.json'}")


if __name__ == "__main__":
    main()

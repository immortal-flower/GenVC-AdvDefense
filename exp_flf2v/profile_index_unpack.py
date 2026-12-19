"""Measure disk reads and in-memory unpacking of paired Rice/TDC2 archives."""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sde_rf_wan.turbo_codebook import TurboBitstream


def elapsed_ms(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns() - start) / 1e6


def measure_pair(folder, repeats):
    reference_file = folder / "fixed_width.tdcm"
    if not reference_file.is_file():
        reference_file = folder / "fixed-width.tdcm"
    reference = TurboBitstream.load(str(reference_file))
    timings = {}
    for mode in ("rice", "combinatorial"):
        path = folder / f"{mode}.tdc2"
        reads = [elapsed_ms(path.read_bytes) for _ in range(repeats)]
        payload = reads[0][0]
        loader = lambda: TurboBitstream.load(str(path))
        with patch.object(Path, "read_bytes", return_value=payload):
            decoded, first = elapsed_ms(loader)
            if decoded != dict(reference, index_coding=mode):
                raise ValueError(f"Decoded trajectory differs: {path}")
            warm = [elapsed_ms(loader)[1] for _ in range(repeats)]
        timings[mode] = dict(read_ms=median(ms for _, ms in reads),
                             first_memory_unpack_ms=first, warm_memory_unpack_ms=median(warm))
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    folders = sorted(path.parent for path in args.input.rglob("combinatorial.tdc2"))
    if not folders:
        raise FileNotFoundError(f"No paired streams under {args.input}")
    rows = {folder.relative_to(args.input).as_posix(): measure_pair(folder, args.repeats)
            for folder in folders}
    summary = dict(gops=len(rows), repeats=args.repeats,
                   median_gop={mode: {key: median(row[mode][key] for row in rows.values())
                                      for key in next(iter(rows.values()))[mode]}
                               for mode in ("rice", "combinatorial")}, rows=rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary["median_gop"], indent=2))
    if args.profile:
        path = folders[0] / "combinatorial.tdc2"
        payload = path.read_bytes()
        with patch.object(Path, "read_bytes", return_value=payload):
            profiler = cProfile.Profile()
            profiler.runcall(TurboBitstream.load, str(path))
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(12)


if __name__ == "__main__":
    main()

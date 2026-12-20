"""Summarize paired, already-saved attention reports without importing torch."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


FIELDS = {
    "self": ("mean_logit",),
    "image": ("mean_logit", "first_mean_logit", "last_mean_logit", "output_rms"),
}


def read_report(path):
    items = json.loads(path.read_text(encoding="utf-8-sig"))
    if len(items) != 1:
        raise ValueError(f"Expected one decode: {path}")
    report = items[0]
    observations = report["observations"]
    if not observations:
        raise ValueError(f"Empty observations: {path}")
    for kind in FIELDS:
        if sum(v["kind"] == kind for v in observations) != report[kind + "_calls"]:
            raise ValueError(f"Inconsistent call count: {path}")
    return report


def summarize_pair(clean, gray, gop):
    a, b = clean["observations"], gray["observations"]
    if [x["kind"] for x in a] != [x["kind"] for x in b]:
        raise ValueError(f"GOP {gop}: attention call order differs")
    rows = []
    for kind, fields in FIELDS.items():
        pairs = [(x, y) for x, y in zip(a, b) if x["kind"] == kind]
        if not pairs:
            raise ValueError(f"GOP {gop}: no {kind} calls")
        for f in fields:
            xs, ys = zip(*[(float(x[f]), float(y[f])) for x, y in pairs])
            if not all(math.isfinite(v) for v in (*xs, *ys)):
                raise ValueError(f"GOP {gop}: nonfinite {kind}/{f}")
            ds = [y-x for x, y in zip(xs, ys)]
            rows.append({
                "GOP": gop, "Kind": kind, "Metric": f, "Calls": len(ds),
                "CleanMean": statistics.mean(xs), "GrayMean": statistics.mean(ys),
                "MeanDelta": statistics.mean(ds),
                "MedianDelta": statistics.median(ds),
                "MeanAbsDelta": statistics.mean(map(abs, ds)),
                "DecreasePercent": 100 * sum(d < 0 for d in ds) / len(ds),
                "IncreasePercent": 100 * sum(d > 0 for d in ds) / len(ds),
            })
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gops", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = []
    for g in args.gops:
        clean = read_report(args.root / f"clean_gop{g}-attention.json")
        gray = read_report(args.root / f"gray_gop{g}-attention.json")
        rows.extend(summarize_pair(clean, gray, g))
    out = args.out or args.root / "attention_call_summary.csv"
    with out.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} diagnostic rows: {out}")


if __name__ == "__main__":
    main()

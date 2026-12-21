"""Check the paired runs and summarize speedups relative to the second variant."""

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def summarize(path):
    with path.open() as stream:
        reader = csv.DictReader(stream)
        mode = "policy" if "policy" in reader.fieldnames else "fold_layout"
        rows = list(reader)
    first, second = ("auto", "portable") if mode == "policy" else ("column", "row")
    pairs = defaultdict(dict)
    selected = defaultdict(set)
    for row in rows:
        key = tuple(row[k] for k in ("consumer", "layout", "operation", "threads", "rows", "cols"))
        pair = pairs[key, int(row["block"])]
        label = row[mode]
        assert label not in pair
        pair[label] = row
        assert math.isfinite(float(row["ns"])) and float(row["ns"]) > 0
        assert float(row["max_kkt"]) <= 1.01e-7
        limit = 1e-6 if key[0] == "shrinkage" else 1e-10
        assert float(row["max_scaled_difference"]) <= limit
        if key[2] == "cv":
            selected[key].add(int(row["selected"]))
    assert all(len(indices) == 1 for indices in selected.values())
    cases = defaultdict(list)
    for (key, block), pair in pairs.items():
        assert set(pair) == {first, second} and pair[first]["reps"] == pair[second]["reps"]
        cases[key].append((block, float(pair[first]["ns"]), float(pair[second]["ns"])))
    if path.name == "recheck.csv":
        assert set(cases) == {("shrinkage", "row", "fit", "4", "536", "1024")}
    else:
        assert len(cases) == (84 if mode == "policy" else 6)
    count = len(next(iter(cases.values())))
    assert count >= 2
    groups = defaultdict(list)
    for key, times in sorted(cases.items()):
        assert sorted(b for b, _, _ in times) == list(range(count))
        ratios = [y / x for _, x, y in times]
        median = statistics.median(ratios)
        groups[key[:4]].append(median)
        q1, _, q3 = statistics.quantiles(ratios, method="inclusive")
        ms = [statistics.median(t[i] for t in times) / 1e6 for i in [1, 2]]
        print(*key, f"{ms[0]:.4f} vs {ms[1]:.4f} ms, {median:.3f}x [{q1:.3f}, {q3:.3f}]")
    print(f"Median paired speedups across shapes ({second} / {first})")
    for key, ratios in groups.items():
        print(*key, f"{statistics.median(ratios):.3f}x")
    for name in sorted({r["consumer"] for r in rows}):
        matched = [r for r in rows if r["consumer"] == name]
        print(name, "max KKT", max(float(r["max_kkt"]) for r in matched),
              "max scaled difference", max(float(r["max_scaled_difference"]) for r in matched))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["policy.csv", "folds.csv"]:
        summarize(Path(name))

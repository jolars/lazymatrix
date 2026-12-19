"""Summarize paired speedups, weighting each shape equally."""
from collections import defaultdict
import csv
from statistics import median

modes = ["current", "matched", "flags", "global", "outer", "prepared"]
samples = defaultdict(lambda: defaultdict(dict))
with open("timings.csv") as f:
    for block, mode, op, n, p, ns in list(csv.reader(f))[1:]:
        samples[op, int(n), int(p)][int(block)][mode] = float(ns)
assert len(samples) == 27
for ref in ["current", "matched"]:
    print("Relative to", ref, *modes)
    groups = defaultdict(list)
    for (op, n, p), blocks in samples.items():
        assert len(blocks) == 12
        row = [
            median(values[ref] / values[m] for values in blocks.values())
            for m in modes
        ]
        groups[op].append(row)
        if op == "path":
            print(n, p, *(round(x, 3) for x in row),
                  "outer wins", sum(v[ref] > v["outer"] for v in blocks.values()))
        else:
            groups[op + (" short" if n <= 65 else " long")].append(row)
    for group, rows in groups.items():
        print(group, *(round(median(col), 3) for col in zip(*rows)))

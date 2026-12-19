"""Summarize paired times from run.py."""
import csv
from collections import defaultdict
from statistics import median
import sys

samples = defaultdict(lambda: defaultdict(dict))
with open(sys.argv[1]) as source:
    for block, variant, dtype, op, n, p, workers, ns in list(csv.reader(source))[1:]:
        samples[dtype, op, n, p, workers][int(block)][variant] = int(ns)
assert len(samples) == 48
groups = defaultdict(list)
for (dtype, op, n, p, workers), blocks in samples.items():
    assert len(blocks) == 12
    gains = [
        median(values["base"] / values[variant] for values in blocks.values())
        for variant in ("cache", "outer")
    ]
    name = op.rstrip("0123456789")
    for group in ("all", name, name + "/" + workers):
        groups[group].append(gains)
    print(dtype, op, n, p, workers, *(round(x, 3) for x in gains))
for group, pairs in groups.items():
    print(group, len(pairs), *(round(median(v), 3) for v in zip(*pairs)))

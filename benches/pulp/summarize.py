"""Combine complete paired rounds and summarize eligible shapes per kernel."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

directory = Path(sys.argv[1])
intrinsics = sys.argv[2:] == ["std-arch"]
comparison = "std_arch" if intrinsics else "dispatch"
variants = ("current", comparison, "explicit")


def eligible(scalar, op, rows, right):
    if op == "gram":
        return rows >= 4 and right >= (16 if scalar == "f32" else 8)
    if scalar == "f32" and op in ("raw", "centered"):
        return rows >= 64 and (op != "raw" or rows <= 8192)
    return rows >= 32


def collect():
    for profile in (1, 16, "separate"):
        units = 1 if profile == 1 else 16
        layout = "separate" if profile == "separate" else "combined"
        for target in ("x86-64", "native"):
            samples = defaultdict(dict)
            with (directory / f"{target}-{profile}.csv").open() as f:
                for scalar, op, n, cols, right, diag, rnd, variant, calls, ns in list(
                    csv.reader(f)
                )[1:]:
                    key = (scalar, op, int(n), int(cols), int(right), diag, int(calls))
                    index = (int(rnd), variant)
                    assert index not in samples[key] and float(ns) > 0
                    samples[key][index] = float(ns)
            assert len(samples) == 92
            for key, times in samples.items():
                rounds = len(times) // 3
                assert rounds >= 6 and rounds % 6 == 0 and len(times) == 3 * rounds
                paired = [[times[i, v] for v in variants] for i in range(1, rounds + 1)]
                yield (target, units, layout, *key), paired


def paired_changes(pairs, variant, ref=0):
    return [100 * (row[variant] / row[ref] - 1) for row in pairs]


with (
    (directory / "samples.csv").open("w") as raw,
    (directory / "summary.csv").open("w") as summary,
):
    data = csv.writer(raw, lineterminator="\n")
    stats = csv.writer(summary, lineterminator="\n")
    dims = [
        "target",
        "units",
        "layout",
        "scalar",
        "kernel",
        "rows",
        "cols",
        "right",
        "diagonal",
        "calls",
    ]
    ns = [v + "_ns" for v in variants]
    data.writerow(dims + ["round"] + ns)
    columns = dims + ["eligible"] + ns + [comparison + "_pct", "explicit_pct"]
    if intrinsics:
        columns += ["std_arch_vs_explicit_pct", "paired_q1_pct", "paired_q3_pct"]
    stats.writerow(columns)
    groups = defaultdict(list)
    for key, paired in collect():
        target, units, layout, scalar, op, n, _, right, *_ = key
        for i, times in enumerate(paired, 1):
            data.writerow([*key, i, *times])
        medians = [round(median(values), 4) for values in zip(*paired)]
        changes = [median(paired_changes(paired, i)) for i in (1, 2)]
        if intrinsics:
            relative = paired_changes(paired, 1, ref=2)
            changes.append(median(relative))
            q1, _, q3 = quantiles(relative, method="inclusive")
            spread = [q1, q3]
        else:
            spread = []
        keep = eligible(scalar, op, n, right)
        stats.writerow(
            [*key, int(keep), *medians, *(round(x, 2) for x in changes + spread)]
        )
        if keep:
            groups[target, units, layout, scalar, op].append(changes)
    for key, changes in groups.items():
        print(*key, len(changes), *(f"{median(x):+.1f}%" for x in zip(*changes)))

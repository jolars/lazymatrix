#!/usr/bin/env python3
"""Alternate scan measurements, evicting only fixture files in cold runs."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys


def evict(files):
    for path in files:
        with path.open("rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("workload", nargs="+")
    parser.add_argument("--variant", nargs=3, action="append", required=True,
                        metavar=("LABEL", "EXECUTABLE", "POLICY"))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--cpus", default="4-7")
    parser.add_argument("--memory-max", help="Limit each scan's cgroup, for example 192M")
    args = parser.parse_args()

    files = sorted(path for path in args.dataset.rglob("*") if path.is_file())
    if not files:
        parser.error("dataset has no files")
    launch = ["taskset", "-c", args.cpus]
    if args.memory_max:
        launch = ["systemd-run", "--user", "--scope", "--quiet", "-p",
                  f"MemoryMax={args.memory_max}", "-p", "MemorySwapMax=0", "--", *launch]
    writer = csv.writer(sys.stdout)
    writer.writerow(["workload", "variant", "sample", "elapsed_ms", "peak_rss_kib",
                     "disk_read_bytes", "result_hash"])
    for work in args.workload:
        checksum = None
        for i in range(args.repeats):
            # Rotate which variant runs first so drift does not favor one path.
            offset = i % len(args.variant)
            for label, binary, policy in args.variant[offset:] + args.variant[:offset]:
                if args.cold:
                    evict(files)
                data = subprocess.run(
                    [*launch, binary, "run", str(args.dataset), policy, work],
                    check=True, stdout=subprocess.PIPE, text=True,
                ).stdout.strip().split(",")
                if len(data) != 4:
                    raise RuntimeError(f"unexpected benchmark output: {data}")
                if checksum is not None and data[-1] != checksum:
                    raise RuntimeError(f"result changed for {work}, {label}")
                checksum = data[-1]
                writer.writerow([work, label, i + 1, *data])
                sys.stdout.flush()


if __name__ == "__main__":
    main()

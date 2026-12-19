"""Run two balanced cycles on a single logical CPU."""
import csv
import os
from pathlib import Path
import subprocess
import sys

binary = Path(sys.argv[1]).resolve()
os.sched_setaffinity(0, {int(sys.argv[2])})
modes = ["current", "matched", "flags", "global", "outer", "prepared"]
reference = {}
with open("timings.csv", "w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["block", "mode", "operation", "rows", "cols", "ns"])
    for block in range(12):
        # Williams design balances position and immediate predecessors.
        order = [modes[(i + block) % 6] for i in [0, 1, 5, 2, 4, 3]]
        if block >= 6:
            order.reverse()
        for mode in order:
            for name in ["micro", "path"]:
                lines = subprocess.check_output(
                    [binary / name], env=dict(os.environ, MODE=mode), text=True
                ).splitlines()
                if name == "micro":
                    assert len(lines) == 22
                    for line in lines:
                        op, n, p, ns = line.split(",")
                        writer.writerow([block, mode, op, n, p, round(float(ns), 5)])
                else:
                    assert len(lines) == 6
                    for line in lines[1:]:
                        n, p, seconds, *checks = line.split(",")
                        assert reference.setdefault((n, p), checks) == checks, (mode, line)
                        writer.writerow([block, mode, "path", n, p, round(float(seconds) * 1e9)])
            out.flush()
        print("Completed block", block + 1, flush=True)

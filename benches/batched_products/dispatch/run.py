"""Build and compare generic x86-64 product dispatch variants on Linux."""
import csv
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
variants = ("base", "cache", "outer")


def build(work, variant):
    tree = work / variant
    tree.mkdir()
    with subprocess.Popen(
        ["git", "archive", "f58e809"], cwd=here.parents[2], stdout=subprocess.PIPE
    ) as archive:
        subprocess.run(["tar", "-x"], cwd=tree, stdin=archive.stdout, check=True)
        assert archive.wait() == 0
    if variant != "base":
        subprocess.run(
            ["git", "apply", "--unidiff-zero", here / (variant + ".patch")],
            cwd=tree, check=True,
        )
    shutil.copy(here / "products.rs", tree / "examples/probe_products.rs")
    messages = subprocess.check_output(
        ["cargo", "build", "--release", "--locked", "--example", "probe_products",
         "--features", "ndarray_v0_17,parallel", "--message-format=json",
         "--target-dir", work / "target"],
        cwd=tree, text=True,
    )
    exe = next(m["executable"] for m in map(json.loads, messages.splitlines())
               if m.get("executable"))
    shutil.copy2(exe, work / (variant + "-bin"))


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for variant in variants:
        build(work, variant)
    with open(sys.argv[1], "x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow("block variant scalar operation rows cols threads ns".split())
        for block, order in enumerate(list(itertools.permutations(variants)) * 2):
            for variant in order:
                lines = subprocess.check_output(
                    ["taskset", "-c", "8-11", work / (variant + "-bin")], text=True
                ).splitlines()
                assert len(lines) == 48
                for line in lines:
                    writer.writerow([block, variant, *line.split(",")])
                output.flush()

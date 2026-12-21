"""Cross-check each variant in a separate executable, with 16 codegen units."""

import csv
import itertools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
intrinsics = sys.argv[2:] == ["std-arch"]
variants = ("current", "std_arch" if intrinsics else "dispatch", "explicit")
features = ["--features", "std-arch"] if intrinsics else []
targets = ("x86-64", "native")
cpu = os.environ.get("CPU", "4")

# Specialize every kernel call, including validation, for one variant.
# With the other variants absent, compare validation traces across processes.
for slot, mode in enumerate(variants):
    crate = out / mode
    subprocess.run([sys.executable, here / "prepare.py", crate], check=True)
    shutil.copy(out / "probe/Cargo.lock", crate)
    path = crate / "src/dense_kernels/measure.rs"
    src = path.read_text()
    constant = ("CURRENT", "SECOND", "EXPLICIT")[slot]
    src = re.sub(r"\b(CURRENT|SECOND|EXPLICIT)>", constant + ">", src)
    src = src.replace("for m in ORDERS[round % 6]", f"for m in [{constant}]")
    src = src.replace("assert_eq!(rounds % 6, 0);", "let _ = ORDERS;")
    src = src.replace(
        "if a.is_nan() {",
        'if std::env::var_os("TRACE").is_some() { println!("{a:?}"); }\n    if a.is_nan() {',
    )
    path.write_text(src)
    for target in targets:
        build = out / f"{mode}-{target}-16"
        env = dict(
            os.environ,
            RUSTFLAGS="-C target-cpu=" + target,
            CARGO_TARGET_DIR=str(build),
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        )
        subprocess.run(
            ["cargo", "build", "--release", "--locked", *features],
            cwd=crate,
            env=env,
            check=True,
        )
        binary = out / f"{mode}-{target}"
        shutil.copy(build / "release/lazymatrix", binary)
        symbols = subprocess.check_output(["nm", "-C", binary], text=True)
        ids = re.findall(r"probe::Kernels>::\w+::<(\d)>", symbols)
        assert set(ids) == {str(slot)}, (mode, ids)
        trace = subprocess.check_output([binary], env=dict(env, ROUNDS="0", TRACE="1"))
        if mode == "current":
            (out / f"{target}.trace").write_bytes(trace)
        else:
            assert trace == (out / f"{target}.trace").read_bytes()

for target in targets:
    with (out / f"{target}-separate.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        for i, order in enumerate(itertools.permutations(variants), 1):
            for mode in order:
                data = subprocess.check_output(
                    ["taskset", "-c", cpu, out / f"{mode}-{target}"],
                    env=dict(os.environ, ROUNDS="1"),
                    text=True,
                )
                header, *rows = csv.reader(data.splitlines())
                if f.tell() == 0:
                    writer.writerow(header)
                assert len(rows) == 92
                for row in rows:
                    assert row[7] == mode
                    row[6] = i
                    writer.writerow(row)

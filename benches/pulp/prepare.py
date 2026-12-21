"""Expose private kernels in a disposable copy. Never edit the library in place."""

import re
import shutil
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]
work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True, exist_ok=False)
src = work / "src"
shutil.copytree(repo / "src", src)
shutil.copy(repo / "Cargo.lock", work)
manifest = (repo / "Cargo.toml").read_text().split("[dev-dependencies]")[0]
manifest = manifest.replace("[features]\n", "[features]\nstd-arch = []\n")
# The probe uses slice::as_chunks, stabilized in Rust 1.88.
manifest = re.sub(
    r'^rust-version = ".*"$', 'rust-version = "1.88.0"', manifest, flags=re.MULTILINE
)
(work / "Cargo.toml").write_text(
    manifest
    + """
[dependencies.pulp]
version = "=0.22.3"
default-features = false
features = ["std", "x86-v3"]

[dependencies.rand]
version = "0.10"
default-features = false
features = ["std"]

[dependencies.rand_chacha]
version = "0.10"
"""
)

# Keep the real dispatchers intact. Reuse their exact arithmetic under the
# pulp target-feature boundary, including the native checked-update loop.
dense = src / "dense_kernels.rs"
original = dense.read_text()
with dense.open("a") as out:
    for name in ("dot_avx2", "add_scaled_checked_avx2"):
        start = original.index("unsafe fn " + name + "<")
        end = original.index("\n}", start) + 2
        body = original[start:end].replace("unsafe fn " + name, "fn plain_" + name)
        out.write("\n#[inline(always)]\n" + body + "\n")
    out.write("\npub(crate) mod probe;\n")

for module, name in (("weighted", "weighted_pair_blocks"), ("gram", "accumulate")):
    path = src / "dense_kernels" / (module + ".rs")
    code = path.read_text()
    marker = "fn " + name + "<"
    assert code.count(marker) == 1
    path.write_text(code.replace(marker, "pub(super) " + marker))

with (src / "lib.rs").open("a") as out:
    out.write("\npub use dense_kernels::probe::run;\n")
(src / "main.rs").write_text("fn main() { lazymatrix::run(); }\n")
for name in ("probe.rs", "explicit.rs", "measure.rs", "std_arch.rs"):
    shutil.copy(here / name, src / "dense_kernels")

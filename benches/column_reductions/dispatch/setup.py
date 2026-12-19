"""Build disposable variants from the recorded LazyMatrix and Shrinkage trees."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
for name, repo, commit in [("lm", here.parents[2], "64948be"), ("shrinkage", sys.argv[2], "70cdd62")]:
    dest = root / name
    dest.mkdir()
    with subprocess.Popen(["git", "archive", commit], cwd=repo, stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-x"], cwd=dest, stdin=archive.stdout, check=True)
        assert archive.wait() == 0
shutil.copy(here / "Cargo.toml.in", root / "Cargo.toml")
(root / "src/bin").mkdir(parents=True)
shutil.copy(here / "micro.rs", root / "src/bin/micro.rs")
shutil.copy(here / "probe.rs", root / "lm/src/probe.rs")


def replace(file, old, new):
    text = file.read_text()
    assert text.count(old) == 1, old
    file.write_text(text.replace(old, new))


path = root / "src/bin/path.rs"
shutil.copy(root / "lm/benches/column_reductions/centered_path.rs", path)
replace(path, "[(536, 128),", "[(32, 128), (64, 512), (536, 128),")
replace(root / "lm/src/lib.rs", "mod dense_kernels;", "mod dense_kernels;\npub mod probe;")
kernels = root / "lm/src/dense_kernels.rs"
replace(kernels, "mod updates;", "pub(crate) mod updates;")
replace(kernels, "unsafe fn centered_dot_avx2<", "pub(crate) unsafe fn centered_dot_avx2<")
replace(root / "lm/src/dense_kernels/updates.rs", "unsafe fn add_centered_avx2<", "pub(crate) unsafe fn add_centered_avx2<")
matrix = root / "lm/src/matrix.rs"
replace(matrix, "    normalization: P,\n}", "    normalization: P,\n    pub(crate) plan: crate::probe::Plan,\n}")
replace(matrix, "            data,\n            normalization,", "            plan: crate::probe::Plan::new(data.nrows()),\n            data,\n            normalization,")
products = root / "shrinkage/src/solver/column_products.rs"
replace(products, """    for (j, value) in output.iter_mut().enumerate() {
        *value = super::dense::column_dot(&matrix.column(j), input, input_sum);
    }""", "    lazymatrix::probe::run::<false, _>(matrix, input, input_sum, output);")
subprocess.run(["cargo", "build", "--release", "--bins"], cwd=root, check=True)

//! Time one scan of an existing filesystem fixture, independently of creation.

use std::{env, error::Error, fs, path::Path, sync::Arc, time::Instant};

use lazymatrix::{
    ColumnNormalization, Execution, LazyMatrix, MatMatInto, MatTransposeMatInto, MatVecInto,
    MatrixRead, MatrixShape, MatrixWrite, ZarrMatrix,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[path = "../tests/common/backend_aliases.rs"]
mod backend_aliases;
use backend_aliases::{zarrs, zarrs_compat};
use zarrs::array::{Array, ArrayBuilder, codec::GzipCodec};
use zarrs::filesystem::FilesystemStore;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [command, root, codec, rows, columns, chunk_rows, chunk_columns] if command == "make" => {
            create(
                Path::new(root), codec, [rows.parse()?, columns.parse()?],
                [chunk_rows.parse()?, chunk_columns.parse()?],
            )
        }
        [command, root, policy, work] if command == "run" => run(Path::new(root), policy, work),
        _ => Err("usage: zarr_read_overlap make PATH bytes|gzip|shard ROWS COLS CHUNK_ROWS CHUNK_COLS\n\
                  or: zarr_read_overlap run PATH serial|auto vector|batch|transpose_batch|selected|standardize".into()),
    }
}

fn create(
    root: &Path,
    codec: &str,
    shape: [u64; 2],
    chunk: [u64; 2],
) -> Result<(), Box<dyn Error>> {
    // Refuse to overwrite an existing dataset, even on a retry.
    fs::create_dir(root)?;
    let store = Arc::new(FilesystemStore::new(root)?);
    let mut builder = ArrayBuilder::new(
        shape.to_vec(),
        chunk.to_vec(),
        zarrs_compat::float64(),
        2.5f64,
    );
    match codec {
        "bytes" => {}
        "gzip" => {
            builder.bytes_to_bytes_codecs(vec![Arc::new(GzipCodec::new(1)?)]);
        }
        "shard" => {
            builder.array_to_bytes_codec(zarrs_compat::sharding_codec([128, 128], true));
        }
        _ => return Err("expected bytes, gzip, or shard".into()),
    }
    let array = builder.build(store, "/matrix")?;
    array.store_metadata()?;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut values = vec![0.0f64; (chunk[0] * chunk[1]) as usize];
    for i in 0..array.chunk_grid_shape()[0] {
        for j in 0..array.chunk_grid_shape()[1] {
            if (i * 13 + j) % 97 == 13 {
                continue;
            }
            for value in &mut values {
                *value = f64::from_bits((rng.random::<u64>() >> 12) | 0x3ff0_0000_0000_0000) - 0.75;
            }
            zarrs_compat::store_chunk(&array, &[i, j], &values)?;
        }
    }
    Ok(())
}

fn linux_counter(path: &str, key: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.lines().find_map(|line| {
        line.strip_prefix(key)?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

fn run(root: &Path, policy: &str, work: &str) -> Result<(), Box<dyn Error>> {
    let array = Array::open(Arc::new(FilesystemStore::new(root)?), "/matrix")?;
    let matrix = ZarrMatrix::<_, f64>::try_new(array)?;
    let (n, p) = (matrix.nrows(), matrix.ncols());
    let execution = match policy {
        "serial" => Execution::serial(),
        "auto" => Execution::default(),
        _ => return Err("expected serial or auto".into()),
    };
    let raw = (&matrix).with_execution(execution);
    let lazy = LazyMatrix::from_column_parts(&raw, Some(vec![0.25; p]), Some(vec![0.5; p]));
    let input = |len| {
        (0..len)
            .map(|i| (i % 7 + 1) as f64 / 8.)
            .collect::<Vec<_>>()
    };
    macro_rules! time_scan {
        ($scan:expr, $values:expr) => {{
            let before = linux_counter("/proc/self/io", "read_bytes:");
            let start = Instant::now();
            $scan;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let read = before
                .zip(linux_counter("/proc/self/io", "read_bytes:"))
                .map_or(0, |(a, b)| b - a);
            let rss = linux_counter("/proc/self/status", "VmHWM:").unwrap_or(0);
            let hash = $values
                .iter()
                .fold(0u64, |h, v| h.rotate_left(5) ^ v.to_bits());
            println!("{ms:.4},{rss},{read},{hash:016x}");
        }};
    }
    match work {
        "vector" => {
            let x = input(p);
            let mut out = vec![0.0; n];
            time_scan!(lazy.matvec_into(&x, &mut out)?, out);
        }
        "batch" | "transpose_batch" => {
            let (rows, cols) = if work == "batch" { (n, p) } else { (p, n) };
            let rhs = Dense::new(cols, 16, input(cols * 16));
            let mut out = Dense::new(rows, 16, vec![0.0; rows * 16]);
            time_scan!(
                if work == "batch" {
                    lazy.matmat_into(&rhs, &mut out)?;
                } else {
                    lazy.mat_transpose_mat_into(&rhs, &mut out)?;
                },
                out.values
            );
        }
        "selected" => {
            let view = lazy.submatrix(3..n / 4 + 5, 5..p - 3);
            let x = input(view.ncols());
            let mut out = vec![0.0; view.nrows()];
            time_scan!(view.matvec_into(&x, &mut out)?, out);
        }
        "standardize" => {
            let fitted;
            time_scan!(
                fitted = ColumnNormalization::standardize().fit(&raw)?,
                fitted.scales().unwrap()
            );
        }
        _ => return Err("unrecognized workload".into()),
    }
    Ok(())
}

struct Dense {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}
impl Dense {
    fn new(rows: usize, columns: usize, values: Vec<f64>) -> Self {
        Self {
            rows,
            columns,
            values,
        }
    }
}
impl MatrixShape for Dense {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.columns
    }
}
impl MatrixRead<f64> for Dense {
    fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.columns + j]
    }
}
impl MatrixWrite<f64> for Dense {
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.values[i * self.columns + j] = value;
    }
}

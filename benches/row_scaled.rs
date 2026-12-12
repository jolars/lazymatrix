//! Compare row-scaled CSC products with explicit scaling loops.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use criterion::{
    BenchmarkGroup, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use lazymatrix::{
    ColumnNormalization, LazyMatrix, MatTransposeVecInto, MatTransposeVecScaledInto, MatVecInto,
    MatVecScaledInto, RowScaled,
};

#[path = "../tests/common/runner.rs"]
mod common;

struct CountedAllocator;
static COUNTING: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

fn record(bytes: usize) {
    if COUNTING.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(bytes, Relaxed);
    }
}

// SAFETY: All pointers and layouts are forwarded unchanged to System.
unsafe impl GlobalAlloc for CountedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountedAllocator = CountedAllocator;

fn count_allocations(name: &str, run: impl FnOnce()) -> (usize, usize) {
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
    run();
    COUNTING.store(false, Relaxed);
    let counts = (CALLS.load(Relaxed), BYTES.load(Relaxed));
    eprintln!(
        "allocations {name}: {} calls, {} bytes per product",
        counts.0, counts.1
    );
    counts
}

const INITIAL: f64 = 3.0;
const ALPHA: f64 = 1.5;
const BETA: f64 = -0.5;

fn measure(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    expected: &[f64],
    mut product: impl FnMut(&mut Vec<f64>),
) {
    let mut out = vec![INITIAL; expected.len()];
    product(&mut out);
    common::assert_close(&out, expected, 1e-10);
    out.fill(INITIAL);
    count_allocations(name, || {
        product(black_box(&mut out));
        black_box(&out);
    });
    group.bench_function(name, |b| {
        b.iter(|| {
            product(black_box(&mut out));
            black_box(&out);
        });
    });
}

fn compare(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    len: usize,
    mut manual: impl FnMut(&mut Vec<f64>),
    wrapped: impl FnMut(&mut Vec<f64>),
) {
    let mut expected = vec![INITIAL; len];
    manual(&mut expected);
    let manual_name = format!("{name}/manual");
    let wrapped_name = format!("{name}/row_scaled");
    if std::env::var_os("ROW_SCALED_REVERSE").is_some() {
        measure(group, &wrapped_name, &expected, wrapped);
        measure(group, &manual_name, &expected, manual);
    } else {
        measure(group, &manual_name, &expected, manual);
        measure(group, &wrapped_name, &expected, wrapped);
    }
}

fn bench_row_scaled(c: &mut Criterion) {
    for (rows, cols, density) in [(8192, 128, 0.01), (1024, 256, 0.1)] {
        let tm = common::random_matrix(395, rows, cols, density);
        let mut triplets = sprs::TriMat::with_capacity((rows, cols), tm.triplets.len());
        for (i, j, value) in tm.triplets {
            triplets.add_triplet(i, j, value);
        }
        let csc = triplets.to_csc::<usize>();
        eprintln!("{rows} x {cols} CSC, {} stored entries", csc.nnz());
        let design = LazyMatrix::new(&csc, ColumnNormalization::standardize()).unwrap();
        let d: Vec<f64> = (0..rows).map(|i| (i % 7) as f64 / 2.0).collect();
        let op = RowScaled::new(&design, &d);
        let x = common::random_vec(396, cols);
        let u = common::random_vec(397, rows);
        let mut scratch = vec![0.0; rows];
        let mut manual_scratch = vec![0.0; rows];
        let mut group = c.benchmark_group(format!("row_scaled/{rows}x{cols}"));

        compare(
            &mut group,
            "forward",
            rows,
            |out| {
                design.matvec_into(black_box(&x), out).unwrap();
                for (value, &d) in out.iter_mut().zip(&d) {
                    *value *= d;
                }
            },
            |out| op.matvec_into(black_box(&x), out).unwrap(),
        );

        let scale_input = |scratch: &mut [f64]| {
            for ((value, &d), &input) in scratch.iter_mut().zip(&d).zip(black_box(&u)) {
                *value = d * input;
            }
        };
        compare(
            &mut group,
            "transpose",
            cols,
            |out| {
                scale_input(&mut manual_scratch);
                design.mat_transpose_vec_into(&manual_scratch, out).unwrap();
            },
            |out| {
                op.mat_transpose_vec_with_workspace(black_box(&u), out, &mut scratch)
                    .unwrap();
            },
        );

        compare(
            &mut group,
            "fused_forward",
            rows,
            |out| {
                design
                    .matvec_into(black_box(&x), &mut manual_scratch)
                    .unwrap();
                for ((value, &d), &product) in out.iter_mut().zip(&d).zip(&manual_scratch) {
                    *value = ALPHA * (d * product) + BETA * *value;
                }
            },
            |out| {
                op.matvec_scaled_with_workspace(ALPHA, black_box(&x), BETA, out, &mut scratch)
                    .unwrap();
            },
        );

        compare(
            &mut group,
            "fused_transpose",
            cols,
            |out| {
                scale_input(&mut manual_scratch);
                design
                    .mat_transpose_vec_scaled_into(ALPHA, &manual_scratch, BETA, out)
                    .unwrap();
            },
            |out| {
                op.mat_transpose_vec_scaled_with_workspace(
                    ALPHA,
                    black_box(&u),
                    BETA,
                    out,
                    &mut scratch,
                )
                .unwrap();
            },
        );
        group.finish();

        let mut forward = vec![INITIAL; rows];
        let mut transpose = vec![INITIAL; cols];
        count_allocations("transpose/convenience", || {
            op.mat_transpose_vec_into(black_box(&u), black_box(&mut transpose))
                .unwrap();
        });
        count_allocations("fused_forward/convenience", || {
            op.matvec_scaled_into(ALPHA, black_box(&x), BETA, black_box(&mut forward))
                .unwrap();
        });
        count_allocations("fused_transpose/convenience", || {
            op.mat_transpose_vec_scaled_into(ALPHA, black_box(&u), BETA, black_box(&mut transpose))
                .unwrap();
        });
        assert_eq!(
            count_allocations("fused_forward/zero_alpha", || {
                op.matvec_scaled_into(0.0, black_box(&x), BETA, black_box(&mut forward))
                    .unwrap();
            }),
            (0, 0)
        );
        assert_eq!(
            count_allocations("fused_transpose/zero_alpha", || {
                op.mat_transpose_vec_scaled_into(
                    0.0,
                    black_box(&u),
                    BETA,
                    black_box(&mut transpose),
                )
                .unwrap();
            }),
            (0, 0)
        );
    }
}

criterion_group!(benches, bench_row_scaled);
criterion_main!(benches);

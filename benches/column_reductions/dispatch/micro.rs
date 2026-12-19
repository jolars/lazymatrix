use lazymatrix::{LazyMatrix, probe::run};
use ndarray::{Array2, ShapeBuilder};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{hint::black_box, time::Instant};

fn measure<const UPDATE: bool>(rows: usize, cols: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(824);
    let x = Array2::from_shape_fn((rows, cols).f(), |_| rng.random_range(-1.0_f64..1.0));
    let a = LazyMatrix::from_column_parts(&x, Some(vec![0.375; cols]), Some(vec![-1.75; cols]));
    let v: Vec<f64> = (0..if UPDATE { cols } else { rows })
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let sum = v.iter().sum();
    let mut y = vec![0.; if UPDATE { rows } else { cols }];
    let mut reference = y.clone();
    for j in 0..cols {
        let c = a.column(j);
        if UPDATE {
            c.scaled_add_to(v[j], &mut reference);
        } else {
            reference[j] = c.dot_with_sum(v.as_slice(), sum);
        }
    }
    run::<UPDATE, _>(&a, &v, sum, &mut y);
    assert_eq!(y, reference);
    let passes = (6_000_000 / (rows * cols)).max(3);
    let start = Instant::now();
    for _ in 0..passes {
        run::<UPDATE, _>(black_box(&a), black_box(&v), sum, black_box(&mut y));
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / (passes * cols) as f64;
    black_box(y);
    println!("{},{rows},{cols},{ns}", if UPDATE { "add" } else { "dot" });
}
fn main() {
    for rows in [16, 31, 32, 33, 63, 64, 65, 129, 536, 5000] {
        measure::<false>(rows, 128);
        measure::<true>(rows, 128);
    }
    measure::<false>(536, 4096);
    measure::<true>(536, 4096);
}

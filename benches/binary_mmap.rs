//! Compare warm reads into the same reusable buffer, excluding fixture setup.
use lazymatrix::{BinaryLayout, BinaryMatrix, ReadBlock};
use std::{hint::black_box, io::Write, time::Instant};

const ROWS: usize = 40_000;
const COLS: usize = 1024;
const WIDTH: usize = 8;

fn main() -> std::io::Result<()> {
    let mut file = tempfile::NamedTempFile::new()?;
    let mut bytes = vec![0; ROWS * 8];
    for j in 0..COLS {
        for (i, dst) in bytes.chunks_exact_mut(8).enumerate() {
            dst.copy_from_slice(&((j * ROWS + i) as f64).to_le_bytes());
        }
        file.write_all(&bytes)?;
    }
    file.flush()?;
    let open = || BinaryMatrix::<f64>::open(file.path(), [ROWS, COLS], BinaryLayout::ColumnMajor);
    let ordinary = open()?;
    // SAFETY: this private fixture is never modified after initialization.
    let mapped = unsafe { open()?.into_mapped()? };
    let mut buf = vec![0.; ROWS * WIDTH];
    println!("operation\tround\treader\tseconds");
    for (operation, width) in [("scan", WIDTH), ("column", 1)] {
        let mut readers = [("read", &ordinary), ("mmap", &mapped)];
        for round in 0..=8 {
            for (name, reader) in readers {
                let start = Instant::now();
                for k in (0..COLS).step_by(width) {
                    // An odd stride permutes all 1024 columns exactly once.
                    let j = if width == 1 { k * 317 % COLS } else { k };
                    let block = reader.read_block(0..ROWS, j..j + width, &mut buf)?;
                    black_box(block.values());
                    if round == 0 {
                        for (i, &v) in block.values().iter().enumerate() {
                            assert_eq!(v, (j * ROWS + i) as f64);
                        }
                    }
                }
                let seconds = start.elapsed().as_secs_f64();
                if round > 0 {
                    println!("{operation}\t{round}\t{name}\t{seconds}");
                }
            }
            readers.reverse();
        }
    }
    Ok(())
}

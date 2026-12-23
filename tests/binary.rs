use std::{
    io::{ErrorKind, Seek, SeekFrom, Write},
    ops::Range,
};

use lazymatrix::{
    BinaryLayout::{self, ColumnMajor, RowMajor},
    BinaryMatrix, BufferedMatrix, ByteOrder, MatrixShape, ReadBlock,
};
use tempfile::NamedTempFile;

#[path = "common/runner.rs"]
mod common;

fn write_matrix(tm: &common::TestMatrix, layout: BinaryLayout) -> NamedTempFile {
    let mut file = NamedTempFile::new().unwrap();
    let mut bytes = Vec::new();
    match layout {
        RowMajor => {
            for value in tm.dense.iter().flatten() {
                bytes.extend(value.to_le_bytes());
            }
        }
        ColumnMajor => {
            for j in 0..tm.ncols {
                for row in &tm.dense {
                    bytes.extend(row[j].to_le_bytes());
                }
            }
        }
    }
    file.write_all(&bytes).unwrap();
    file
}

#[test]
fn file_backed_normalization_and_products_match_dense_oracle() {
    for layout in [RowMajor, ColumnMajor] {
        common::run_backend_suite(
            |tm| {
                let file = write_matrix(tm, layout);
                let reader =
                    BinaryMatrix::<f64>::open(file.path(), [tm.nrows, tm.ncols], layout).unwrap();
                BufferedMatrix::new(reader, [3, 2])
            },
            |v| v.to_vec(),
            |v| v.clone(),
        );
    }
}

#[test]
fn packed_rectangles_preserve_bits_and_buffer_tail() {
    // Includes signed zero, nonfinite values, and a NaN payload.
    let values = [
        1.25f32,
        -0.,
        f32::INFINITY,
        f32::from_bits(0x7fc01234),
        -5.75,
        f32::NEG_INFINITY,
    ];
    for layout in [RowMajor, ColumnMajor] {
        let indices = match layout {
            RowMajor => [0, 1, 2, 3, 4, 5],
            ColumnMajor => [0, 3, 1, 4, 2, 5],
        };
        for order in [
            ByteOrder::LittleEndian,
            ByteOrder::BigEndian,
            ByteOrder::Native,
        ] {
            let mut file = NamedTempFile::new().unwrap();
            file.write_all(b"hdr").unwrap();
            for index in indices {
                let v = values[index];
                let bytes = match order {
                    ByteOrder::LittleEndian => v.to_le_bytes(),
                    ByteOrder::BigEndian => v.to_be_bytes(),
                    ByteOrder::Native => v.to_ne_bytes(),
                };
                file.write_all(&bytes).unwrap();
            }
            file.write_all(b"trailer").unwrap();
            let matrix =
                BinaryMatrix::<f32>::open_with_options(file.path(), [2, 3], layout, order, 3)
                    .unwrap();
            assert_eq!((matrix.nrows(), matrix.ncols()), (2, 3));
            assert_eq!(
                (matrix.layout(), matrix.byte_order(), matrix.offset()),
                (layout, order, 3)
            );
            for rows in [0..2, 1..2, 0..1, 2..2] {
                for cols in [0..3, 1..3, 0..2, 1..2, 3..3] {
                    let mut buffer = [42.; 8];
                    let block = matrix
                        .read_block(rows.clone(), cols.clone(), &mut buffer)
                        .unwrap();
                    assert_eq!((block.nrows(), block.ncols()), (rows.len(), cols.len()));
                    for (i, row) in rows.clone().enumerate() {
                        for (j, col) in cols.clone().enumerate() {
                            assert_eq!(block.get(i, j).to_bits(), values[3 * row + col].to_bits());
                        }
                    }
                    assert!(buffer[rows.len() * cols.len()..].iter().all(|&v| v == 42.));
                }
            }
        }
    }
}

#[test]
fn reads_cross_scratch_boundaries_and_skip_unselected_lanes() {
    for layout in [RowMajor, ColumnMajor] {
        let mut file = NamedTempFile::new().unwrap();
        let shape = if layout == RowMajor {
            [4, 2051]
        } else {
            [2051, 4]
        };
        let bytes: Vec<_> = (0..4 * 2051)
            .flat_map(|i| (i as f64).to_be_bytes())
            .collect();
        file.write_all(&bytes).unwrap();
        let matrix = BinaryMatrix::<f64>::open_with_options(
            file.path(),
            shape,
            layout,
            ByteOrder::BigEndian,
            0,
        )
        .unwrap();
        for inner in [0..2051, 2..2050] {
            let (rows, cols) = if layout == RowMajor {
                (1..4, inner)
            } else {
                (inner, 1..4)
            };
            let mut buffer = vec![0.; rows.len() * cols.len()];
            let block = matrix
                .read_block(rows.clone(), cols.clone(), &mut buffer)
                .unwrap();
            for (i, row) in rows.enumerate() {
                for (j, col) in cols.clone().enumerate() {
                    let index = if layout == RowMajor {
                        row * 2051 + col
                    } else {
                        col * 2051 + row
                    };
                    assert_eq!(block.get(i, j), index as f64);
                }
            }
        }
    }
}

#[test]
fn invalid_extents_fail_before_reading() {
    let file = NamedTempFile::new().unwrap();
    for (shape, offset, kind) in [
        ([1, 1], 0, ErrorKind::UnexpectedEof),
        ([0, 1], 1, ErrorKind::UnexpectedEof),
        ([1, 1], u64::MAX - 7, ErrorKind::InvalidInput),
        ([usize::MAX, usize::MAX], 0, ErrorKind::InvalidInput),
    ] {
        let err = BinaryMatrix::<f64>::open_with_options(
            file.path(),
            shape,
            RowMajor,
            ByteOrder::Native,
            offset,
        )
        .unwrap_err();
        assert_eq!(err.kind(), kind);
    }
    for shape in [[0, usize::MAX], [usize::MAX, 0]] {
        let reader = BinaryMatrix::<f64>::open(file.path(), shape, ColumnMajor).unwrap();
        assert!(
            reader
                .read_block(0..shape[0], 0..shape[1], &mut [])
                .unwrap()
                .values()
                .is_empty()
        );
    }
}

#[test]
fn short_reads_preserve_the_tail_and_retry_from_the_requested_offset() {
    let mut file = NamedTempFile::new().unwrap();
    let bytes: Vec<_> = (1..=12).flat_map(|v| f64::from(v).to_le_bytes()).collect();
    file.write_all(&bytes).unwrap();
    let matrix = BinaryMatrix::<f64>::open(file.path(), [3, 4], RowMajor).unwrap();
    file.as_file().set_len(10 * 8 + 3).unwrap();
    let mut buffer = [-1.; 6];
    let err = matrix.read_block(1..3, 1..3, &mut buffer).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(&buffer[4..], &[-1.; 2]);
    // The truncated suffix is outside this rectangle.
    assert_eq!(
        matrix.read_block(0..3, 0..2, &mut buffer).unwrap().values(),
        &[1., 2., 5., 6., 9., 10.]
    );
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(&bytes).unwrap();
    assert_eq!(
        matrix.read_block(1..3, 1..3, &mut buffer).unwrap().values(),
        &[6., 7., 10., 11.]
    );
}

#[test]
fn invalid_blocks_panic_before_touching_the_buffer() {
    let file = NamedTempFile::new().unwrap();
    file.as_file().set_len(6 * 8).unwrap();
    let matrix = BinaryMatrix::<f64>::open(file.path(), [2, 3], RowMajor).unwrap();
    for (rows, cols) in [
        (0..2, 0..3),
        (0..0, 0..4),
        (0..3, 0..0),
        (Range { start: 1, end: 0 }, 0..1),
    ] {
        let mut buffer = [42.; 5];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                matrix.read_block(rows, cols, &mut buffer).unwrap();
            }))
            .is_err()
        );
        assert_eq!(buffer, [42.; 5]);
    }
}

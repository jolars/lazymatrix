use std::{
    io::{ErrorKind, Seek, SeekFrom, Write},
    ops::Range,
};

use lazymatrix::{
    BinaryLayout::{self, ColumnMajor, RowMajor},
    BinaryMatrix, BufferedMatrix, ByteOrder, LazyMatrix, MatTransposeVec, MatVec, MatrixShape,
    MatrixTraversal, ReadBlock,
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
fn shared_reader_keeps_overlapping_and_strided_reads_independent() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"hdr").unwrap();
    for i in 0..64 * 64 {
        file.write_all(&(i as f64).to_be_bytes()).unwrap();
    }
    for layout in [RowMajor, ColumnMajor] {
        let reader = BinaryMatrix::<f64>::open_with_options(
            file.path(),
            [64, 64],
            layout,
            ByteOrder::BigEndian,
            3,
        )
        .unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for worker in 0..4 {
                let reader = &reader;
                let start = &start;
                scope.spawn(move || {
                    let mut buffer = [0.; 64 * 4];
                    start.wait();
                    for step in 0..64 {
                        let first = (step + worker * 11) % 61;
                        let outer = first..first + 4;
                        let inner = if step % 2 == 0 { 0..64 } else { 5..37 };
                        let (rows, cols) = match layout {
                            RowMajor => (outer.clone(), inner.clone()),
                            ColumnMajor => (inner.clone(), outer.clone()),
                        };
                        let block = reader.read_block(rows, cols, &mut buffer).unwrap();
                        let expected = outer
                            .flat_map(|lane| inner.clone().map(move |i| (lane * 64 + i) as f64));
                        assert!(block.values().iter().copied().eq(expected));
                    }
                });
            }
        });
    }
}

#[test]
fn file_backed_normalization_and_products_match_dense_oracle() {
    run_file_suite(|reader| reader);
}

#[cfg(feature = "mmap")]
#[test]
fn mapped_normalization_and_products_match_dense_oracle() {
    // SAFETY: the suite owns the private fixture and never changes its contents.
    run_file_suite(|reader| unsafe { reader.into_mapped().unwrap() });
}

fn run_file_suite(prepare: impl Fn(BinaryMatrix) -> BinaryMatrix + Copy) {
    for layout in [RowMajor, ColumnMajor] {
        common::run_backend_suite(
            |tm| {
                let file = write_matrix(tm, layout);
                let reader =
                    BinaryMatrix::<f64>::open(file.path(), [tm.nrows, tm.ncols], layout).unwrap();
                BufferedMatrix::new(prepare(reader), [3, 2])
            },
            |v| v.to_vec(),
            |v| v.clone(),
        );
    }
}

#[test]
fn packed_rectangles_preserve_bits_and_buffer_tail() {
    check_rectangles(|reader| reader);
    #[cfg(feature = "mmap")]
    // SAFETY: the private fixture is complete before mapping and remains unchanged.
    check_rectangles(|reader| unsafe { reader.into_mapped().unwrap() });
}

#[cfg(feature = "mmap")]
#[test]
fn mapping_rechecks_extent_and_handles_empty_payloads() {
    let file = NamedTempFile::new().unwrap();
    file.as_file().set_len(8).unwrap();
    let reader = BinaryMatrix::<f64>::open(file.path(), [1, 1], ColumnMajor).unwrap();
    file.as_file().set_len(0).unwrap();
    // SAFETY: all changes to this private file precede the mapping attempts.
    let result = unsafe { reader.into_mapped() };
    assert_eq!(result.unwrap_err().kind(), ErrorKind::UnexpectedEof);
    let empty = BinaryMatrix::<f64>::open(file.path(), [0, 3], RowMajor).unwrap();
    // SAFETY: the file remains empty.
    let empty = unsafe { empty.into_mapped().unwrap() };
    assert!(
        empty
            .read_block(0..0, 0..3, &mut [])
            .unwrap()
            .values()
            .is_empty()
    );
}

fn check_rectangles(prepare: impl Fn(BinaryMatrix<f32>) -> BinaryMatrix<f32>) {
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
            let matrix = prepare(matrix);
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
                    assert_eq!(block.layout(), layout);
                    let packed: Vec<_> = indices
                        .iter()
                        .copied()
                        .filter(|&k| rows.contains(&(k / 3)) && cols.contains(&(k % 3)))
                        .map(|k| values[k].to_bits())
                        .collect();
                    assert_eq!(
                        block
                            .values()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        packed
                    );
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
fn long_reads_preserve_file_order_and_skip_unselected_lanes() {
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

#[test]
fn column_blocks_preserve_order_across_clipped_products_and_traversal() {
    let offsets = [1e16, -1e16, 0.];
    let scales = [2., -2., 3.];
    let mut file = NamedTempFile::new().unwrap();
    let raw = |i: usize, j: usize| offsets[j] + 2. * ((i + 1) * (j + 1)) as f64;
    for j in 0..3 {
        for i in 0..11 {
            file.write_all(&raw(i, j).to_le_bytes()).unwrap();
        }
    }
    let reader = BinaryMatrix::<f64>::open(file.path(), [11, 3], ColumnMajor).unwrap();
    let weights = vec![1e16, 0.5, -1e16, 1., 1., 3., 1., 1., -2., 2., 1.];
    let coefficients = vec![0.4, -1., 3.];
    let norm = |i, j: usize| (raw(i, j) - offsets[j]) / scales[j];
    for height in [1, 4, 5, 11, 12] {
        let matrix = BufferedMatrix::new(&reader, [height, 2]);
        let mut entries = Vec::new();
        matrix
            .for_each_entry(2..9, 1..3, |i, j, v| entries.push((i, j, v)))
            .unwrap();
        entries.sort_by_key(|&(i, j, _)| (i, j));
        let expected: Vec<_> = (2..9)
            .flat_map(|i| (1..3).map(move |j| (i, j, raw(i, j))))
            .collect();
        assert_eq!(entries, expected);
        let design =
            LazyMatrix::from_column_parts(matrix, Some(offsets.to_vec()), Some(scales.to_vec()));
        for (i, value) in design.matvec(&coefficients).unwrap().iter().enumerate() {
            let expected = (0..3).fold(0., |s, j| s + norm(i, j) * coefficients[j]);
            assert_eq!(value.to_bits(), expected.to_bits());
        }
        for (j, value) in design
            .mat_transpose_vec(&weights)
            .unwrap()
            .iter()
            .enumerate()
        {
            let expected = (0..11).fold(0., |s, i| s + norm(i, j) * weights[i]);
            assert_eq!(value.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn packed_access_hints_survive_reader_wrappers() {
    use lazymatrix::BlockAccess;
    fn hint(reader: impl ReadBlock<f64>) -> Option<BlockAccess> {
        reader.block_access()
    }
    let file = NamedTempFile::new().unwrap();
    file.as_file().set_len(60 * 8).unwrap();
    for layout in [RowMajor, ColumnMajor] {
        let mut reader = BinaryMatrix::<f64>::open(file.path(), [10, 6], layout).unwrap();
        let expected = Some(BlockAccess::Packed(layout));
        assert_eq!(hint(&reader), expected);
        assert_eq!(hint(&mut reader), expected);
        let wrapped = lazymatrix::WithExecution::new(reader, lazymatrix::Execution::serial());
        assert_eq!(hint(wrapped), expected);
    }
}

#[test]
fn widening_preserves_layout_values_and_unused_storage() {
    use lazymatrix::{BlockAccess, WidenF32};
    let values = [
        0.1_f32,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -2.5,
        1.,
        3.,
        4.,
        5.,
        6.,
        7.,
    ];
    for layout in [RowMajor, ColumnMajor] {
        for order in [ByteOrder::LittleEndian, ByteOrder::BigEndian] {
            let mut file = NamedTempFile::new().unwrap();
            file.write_all(&[1, 2, 3]).unwrap();
            for k in 0..15 {
                let x = values[if layout == RowMajor {
                    k
                } else {
                    (k % 3) * 5 + k / 3
                }];
                let bytes = if order == ByteOrder::LittleEndian {
                    x.to_le_bytes()
                } else {
                    x.to_be_bytes()
                };
                file.write_all(&bytes).unwrap();
            }
            let source =
                BinaryMatrix::<f32>::open_with_options(file.path(), [3, 5], layout, order, 3)
                    .unwrap();
            let reader = WidenF32::new(&source);
            assert_eq!(reader.block_access(), Some(BlockAccess::Packed(layout)));
            for (rows, cols) in [(0..3, 0..5), (1..3, 1..4), (0..1, 2..3), (0..0, 0..5)] {
                let mut buf = [99.; 17];
                let block = reader
                    .read_block(rows.clone(), cols.clone(), &mut buf)
                    .unwrap();
                assert_eq!(block.layout(), layout);
                for (i, r) in rows.clone().enumerate() {
                    for (j, c) in cols.clone().enumerate() {
                        let expected = f64::from(values[5 * r + c]);
                        let actual = block.get(i, j);
                        assert!(
                            actual.to_bits() == expected.to_bits()
                                || actual.is_nan() && expected.is_nan()
                        );
                    }
                }
                assert!(buf[rows.len() * cols.len()..].iter().all(|&x| x == 99.));
            }
            let missing = reader.with_missing_value(f32::MIN_POSITIVE);
            assert!(
                missing
                    .read_block(0..1, 2..3, &mut [0.])
                    .unwrap()
                    .get(0, 0)
                    .is_nan()
            );
        }
    }
}

#[test]
fn widening_retries_a_partial_read_without_touching_the_tail() {
    let mut file = NamedTempFile::new().unwrap();
    let bytes: Vec<_> = (1..=9).flat_map(|x| (x as f32).to_le_bytes()).collect();
    file.write_all(&bytes).unwrap();
    let source = BinaryMatrix::<f32>::open(file.path(), [3, 3], ColumnMajor).unwrap();
    let reader = lazymatrix::WidenF32::new(source);
    file.as_file().set_len(27).unwrap();
    let mut buffer = [42.; 11];
    let error = reader.read_block(0..3, 0..3, &mut buffer).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(&buffer[9..], &[42.; 2]);
    file.rewind().unwrap();
    file.write_all(&bytes).unwrap();
    let block = reader.read_block(0..3, 0..3, &mut buffer).unwrap();
    assert_eq!(block.values(), &[1., 2., 3., 4., 5., 6., 7., 8., 9.]);
    assert_eq!(&buffer[9..], &[42.; 2]);
}

#[test]
fn byte_lookup_decodes_all_codes_and_clipped_rectangles_in_file_order() {
    use lazymatrix::{BlockAccess, ByteLookupMatrix};
    let mut table = std::array::from_fn(|i| (255 - i) as f64 * 0.125 - 2.);
    table[0] = -0.;
    table[128] = f64::NAN;
    table[254] = f64::INFINITY;
    table[255] = table[1];
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&[5, 6, 7]).unwrap();
    file.write_all(&std::array::from_fn::<_, 256, _>(|i| i as u8))
        .unwrap();
    for layout in [RowMajor, ColumnMajor] {
        let reader =
            ByteLookupMatrix::open_with_offset(file.path(), [16, 16], layout, 3, table).unwrap();
        assert_eq!(reader.block_access(), Some(BlockAccess::Packed(layout)));
        for (rows, cols) in [
            (0..16, 0..16),
            (1..14, 3..10),
            (15..16, 15..16),
            (0..0, 0..16),
        ] {
            let mut buf = [99.; 258];
            let block = reader
                .read_block(rows.clone(), cols.clone(), &mut buf)
                .unwrap();
            assert_eq!(block.layout(), layout);
            for (i, row) in rows.clone().enumerate() {
                for (j, col) in cols.clone().enumerate() {
                    let code = match layout {
                        RowMajor => row * 16 + col,
                        ColumnMajor => col * 16 + row,
                    };
                    assert_eq!(block.get(i, j).to_bits(), table[code].to_bits());
                }
            }
            assert!(buf[rows.len() * cols.len()..].iter().all(|&x| x == 99.));
        }
    }
}

#[test]
fn byte_lookup_checks_extents_and_recovers_after_a_short_read() {
    use lazymatrix::ByteLookupMatrix;
    let mut file = NamedTempFile::new().unwrap();
    let table = std::array::from_fn(|i| (i * i) as f64);
    file.write_all(&[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(
        ByteLookupMatrix::open(file.path(), [3, 3], RowMajor, table)
            .unwrap_err()
            .kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(
        ByteLookupMatrix::open_with_offset(file.path(), [2, 3], RowMajor, u64::MAX, table)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let reader = ByteLookupMatrix::open(file.path(), [2, 3], RowMajor, table).unwrap();
    let mut buf = [42.; 8];
    file.as_file().set_len(4).unwrap();
    assert_eq!(
        reader.read_block(0..2, 0..3, &mut buf).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(&buf[6..], &[42.; 2]);
    file.seek(SeekFrom::Start(4)).unwrap();
    file.write_all(&[5, 6]).unwrap();
    let block = reader.read_block(0..2, 0..3, &mut buf).unwrap();
    assert_eq!(block.values(), &[1., 4., 9., 16., 25., 36.]);
    assert_eq!(&buf[6..], &[42.; 2]);
}

#[test]
fn integer_blocks_preserve_layout_endpoints_and_missing_codes() {
    use lazymatrix::{BlockAccess, IntegerMatrix};
    macro_rules! check {
        ($ty:ty, $max:expr) => {{
            let data: [$ty; 6] = [1, 2, <$ty>::MIN, $max, 5, 6];
            for order in [ByteOrder::BigEndian, ByteOrder::LittleEndian] {
                let mut file = NamedTempFile::new().unwrap();
                file.write_all(&[42]).unwrap();
                for value in data {
                    let bytes = if order == ByteOrder::BigEndian {
                        value.to_be_bytes()
                    } else {
                        value.to_le_bytes()
                    };
                    file.write_all(&bytes).unwrap();
                }
                for layout in [RowMajor, ColumnMajor] {
                    let reader = IntegerMatrix::<$ty>::open_with_options(
                        file.path(),
                        [2, 3],
                        layout,
                        order,
                        1,
                    )
                    .unwrap();
                    assert_eq!(reader.block_access(), Some(BlockAccess::Packed(layout)));
                    let mut buf = [99.; 7];
                    let block = reader.read_block(0..2, 0..3, &mut buf).unwrap();
                    assert_eq!(block.values(), data.map(|v| v as f64));
                    assert_eq!(buf[6], 99.);
                    let reader = reader.with_missing_value(<$ty>::MIN);
                    let block = reader.read_block(0..2, 1..3, &mut buf).unwrap();
                    assert_eq!(block.layout(), layout);
                    for i in 0..2 {
                        for j in 1..3 {
                            let index = if layout == RowMajor {
                                3 * i + j
                            } else {
                                2 * j + i
                            };
                            let value = block.get(i, j - 1);
                            if index == 2 {
                                assert!(value.is_nan());
                            } else {
                                assert_eq!(value, data[index] as f64);
                            }
                        }
                    }
                    assert_eq!(buf[4..], [5., 6., 99.]);
                }
            }
        }};
    }
    check!(i8, i8::MAX);
    check!(u8, u8::MAX);
    check!(i16, i16::MAX);
    check!(u16, u16::MAX);
    check!(i32, i32::MAX);
    check!(u32, u32::MAX);
    check!(i64, 1 << 62);
    check!(u64, 1 << 63);
}

#[test]
fn wide_integers_require_exact_conversion_except_for_missing_codes() {
    use lazymatrix::IntegerMatrix;
    for value in [i64::MAX, i64::MIN + 1, (1 << 53) + 1] {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&value.to_le_bytes()).unwrap();
        let reader = IntegerMatrix::<i64>::open(file.path(), [1, 1], RowMajor).unwrap();
        let mut buf = [0.];
        assert_eq!(
            reader.read_block(0..1, 0..1, &mut buf).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        let reader = reader.with_missing_value(value);
        assert!(
            reader
                .read_block(0..1, 0..1, &mut buf)
                .unwrap()
                .get(0, 0)
                .is_nan()
        );
    }
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&u64::MAX.to_le_bytes()).unwrap();
    let reader = IntegerMatrix::<u64>::open(file.path(), [1, 1], RowMajor).unwrap();
    assert_eq!(
        reader.read_block(0..1, 0..1, &mut [0.]).unwrap_err().kind(),
        ErrorKind::InvalidData
    );
    file.as_file().set_len(7).unwrap();
    assert_eq!(
        reader.read_block(0..1, 0..1, &mut [0.]).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
}

#[test]
fn selected_rows_keep_column_major_blocks_and_skip_unselected_codes() {
    use lazymatrix::{IntegerMatrix, SelectedRows};
    let mut file = NamedTempFile::new().unwrap();
    for x in [1i64, i64::MAX, 3, 4, 5, 6, 7, 8] {
        file.write_all(&x.to_le_bytes()).unwrap();
    }
    let reader = IntegerMatrix::<i64>::open(file.path(), [4, 2], ColumnMajor).unwrap();
    let rows = SelectedRows::new(&reader, &[0, 2, 3, 0]);
    let mut buf = [0.; 8];
    let b = rows.read_block(0..4, 0..2, &mut buf).unwrap();
    assert_eq!(b.layout(), ColumnMajor);
    assert_eq!(b.values(), &[1., 3., 4., 1., 5., 7., 8., 5.]);
    assert!(
        rows.with_read_ahead(8)
            .read_block(0..4, 0..2, &mut buf)
            .is_err()
    );
}

#[test]
fn paired_column_batches_keep_row_order_across_indexed_blocks() {
    let mut file = NamedTempFile::new().unwrap();
    let values: Vec<_> = (0..60).map(|i| (i * 13 % 29) as f32).collect();
    for value in &values {
        file.write_all(&value.to_le_bytes()).unwrap();
    }
    let reader = BinaryMatrix::<f32>::open(file.path(), [60, 1], ColumnMajor).unwrap();
    let rows: Vec<_> = (2..60).step_by(2).collect();
    let selected = lazymatrix::SelectedRows::new(&reader, &rows).with_read_ahead(32);
    // Both blocks start at a nonzero source row. The second has a scalar tail.
    let matrix = BufferedMatrix::new(selected, [32, 1]);
    let params =
        lazymatrix::ColumnNormalizationParams::from_parts(1, Some(vec![3.25]), Some(vec![-7.]));
    let x: Vec<_> = (0..rows.len()).map(|i| [1e9, 1., -1e9][i % 3]).collect();
    let y: Vec<_> = (0..rows.len()).map(|i| i as f32 + 0.125).collect();
    let expected = |input: &[f32]| {
        rows.iter()
            .zip(input)
            .fold(0., |sum, (&row, &v)| sum + ((values[row] - 3.25) / -7.) * v)
    };
    let (mut u, mut v) = ([0.], [0.]);
    matrix
        .mat_transpose_vec_pair_into(&params, [&x, &y], [&mut u, &mut v])
        .unwrap();
    assert_eq!((u[0], v[0]), (expected(&x), expected(&y)));
}

#[test]
fn selected_products_use_logical_order_across_gaps_and_block_edges() {
    use lazymatrix::SelectedRows;
    let ids = [6, 0, 2, 3, 5, 6, 0, 0, 5];
    let centers = [1e16, -2., 4., 1., 0.];
    let scales = [2., -3., 1., 7., 13.];
    let x = vec![1., 2., -1., 3., 0.5];
    let y = vec![1e16, 1., -1e16, 0.25, 2., -1., 3., 4., 1.];
    let raw = |i: usize, j: usize| {
        if i == 1 || i == 4 {
            f64::NAN
        } else {
            centers[j] + (2 * i + 3 * j) as f64
        }
    };
    let normalized = |i: usize, j: usize| (raw(ids[i], j) - centers[j]) / scales[j];
    let forward: Vec<_> = (0..ids.len())
        .map(|i| (0..5).fold(0., |sum, j| sum + normalized(i, j) * x[j]))
        .collect();
    let transpose: Vec<_> = (0..5)
        .map(|j| (0..ids.len()).fold(0., |sum, i| sum + normalized(i, j) * y[i]))
        .collect();
    for layout in [RowMajor, ColumnMajor] {
        let mut file = NamedTempFile::new().unwrap();
        for k in 0..35 {
            let v = if layout == RowMajor {
                raw(k / 5, k % 5)
            } else {
                raw(k % 7, k / 7)
            };
            file.write_all(&v.to_le_bytes()).unwrap();
        }
        let reader = BinaryMatrix::<f64>::open(file.path(), [7, 5], layout).unwrap();
        for shape in [[1, 1], [4, 3], [7, 2], [9, 5]] {
            let selected = SelectedRows::new(&reader, &ids).with_read_ahead(100);
            let matrix = BufferedMatrix::new(&selected, shape);
            assert_eq!(
                matrix
                    .matvec_normalized(&x, Some(&centers), Some(&scales))
                    .unwrap(),
                forward
            );
            assert_eq!(
                matrix
                    .mat_transpose_vec_normalized(&y, Some(&centers), Some(&scales))
                    .unwrap(),
                transpose
            );
            let params = lazymatrix::ColumnNormalizationParams::from_parts(
                5,
                Some(centers.to_vec()),
                Some(scales.to_vec()),
            );
            let other = vec![0.125; ids.len()];
            let (mut a, mut b) = ([0.; 5], [0.; 5]);
            matrix
                .mat_transpose_vec_pair_into(&params, [&y, &other], [&mut a, &mut b])
                .unwrap();
            assert_eq!(a.as_slice(), transpose);
            assert_eq!(params.apply(matrix).mat_transpose_vec(&other).unwrap(), b);
        }
    }
}

#[cfg(feature = "mmap")]
#[test]
fn mapped_columns_require_aligned_native_column_major_storage() {
    use lazymatrix::RawColumn;
    let mut file = NamedTempFile::new().unwrap();
    for x in 0..7 {
        file.write_all(&(x as f32).to_ne_bytes()).unwrap();
    }
    let foreign = if cfg!(target_endian = "little") {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };
    for (layout, order, offset) in [
        (RowMajor, ByteOrder::Native, 4),
        (ColumnMajor, foreign, 4),
        (ColumnMajor, ByteOrder::Native, 1),
        (ColumnMajor, ByteOrder::Native, 4),
    ] {
        let reader =
            BinaryMatrix::<f32>::open_with_options(file.path(), [3, 2], layout, order, offset)
                .unwrap();
        assert!(reader.borrow_column(1).is_none());
        // SAFETY: this test never changes the private fixture after writing it.
        let mapped = unsafe { reader.into_mapped().unwrap() };
        let column = mapped.borrow_column(1);
        if layout == ColumnMajor && order == ByteOrder::Native && offset == 4 {
            assert_eq!(column.unwrap().dense_values().unwrap(), &[4., 5., 6.]);
        } else {
            assert!(column.is_none());
        }
    }
}

#[cfg(feature = "mmap")]
#[test]
fn indexed_mapped_columns_match_gathered_arithmetic() {
    use lazymatrix::{BlockColumn, RawColumn, SelectedRows};
    let mut file = NamedTempFile::new().unwrap();
    let center = 1e12;
    let values: Vec<f64> = (0..89).map(|i| center + (i % 19) as f64 / 7.).collect();
    for x in &values {
        file.write_all(&x.to_ne_bytes()).unwrap();
    }
    let reader = BinaryMatrix::<f64>::open_with_options(
        file.path(),
        [89, 1],
        ColumnMajor,
        ByteOrder::Native,
        0,
    )
    .unwrap();
    // SAFETY: the private fixture remains unchanged throughout the test.
    let mapped = unsafe { reader.into_mapped().unwrap() };
    let source = mapped.borrow_column(0).unwrap();
    let indices: Vec<_> = (0..107).map(|i| (i * 13 + 5) % 89).collect();
    for n in [0, 1, 7, 8, 31, 32, 63, 64, 107] {
        let rows = &indices[..n];
        let selected = SelectedRows::new(&mapped, rows);
        let raw = selected.borrow_column(0).unwrap();
        assert!(raw.dense_values().is_none());
        let (data, map) = raw.indexed_values().unwrap();
        assert!(std::ptr::eq(data, source.dense_values().unwrap()));
        assert!(std::ptr::eq(map, rows));
        assert!(SelectedRows::new(&selected, &[]).borrow_column(0).is_none());
        let packed: Vec<_> = rows.iter().map(|&i| values[i]).collect();
        let vector: Vec<_> = (0..n).map(|i| (i as f64 - 17.) / 13.).collect();
        for c in [0., center] {
            let matrix = LazyMatrix::from_column_parts(&selected, Some(vec![c]), Some(vec![-2.]));
            let a = matrix.normalize_column(0, raw);
            let b = matrix.normalize_column(0, BlockColumn::new(&packed));
            assert_eq!(a.sum().to_bits(), b.sum().to_bits());
            assert_eq!(a.norm_squared().to_bits(), b.norm_squared().to_bits());
            assert_eq!(a.dot(&vector).to_bits(), b.dot(&vector).to_bits());
            let mut x = vector.clone();
            let mut y = vector.clone();
            assert!(a.raw().affine_add_to_checked(0.25, 0., &mut x));
            assert!(b.raw().affine_add_to_checked(0.25, 0., &mut y));
            assert_eq!(x, y);
        }
    }
}

#[cfg(feature = "mmap")]
#[test]
fn uncentered_mapped_dots_ignore_overflowing_vector_sums() {
    use lazymatrix::SelectedRows;
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&[0; 16]).unwrap();
    let reader = BinaryMatrix::<f64>::open_with_options(
        file.path(),
        [2, 1],
        ColumnMajor,
        ByteOrder::Native,
        0,
    )
    .unwrap();
    // SAFETY: this private fixture stays unchanged while mapped.
    let mapped = unsafe { reader.into_mapped().unwrap() };
    let selected = SelectedRows::new(&mapped, &[1, 0]);
    let matrix =
        LazyMatrix::from_column_parts(BufferedMatrix::new(&selected, [1, 1]), None, Some(vec![2.]));
    let x = vec![f64::MAX; 2];
    let expected = matrix.mat_transpose_vec(&x).unwrap()[0];
    assert_eq!(expected, 0.);
    for raw in [
        selected.borrow_column(0).unwrap(),
        mapped.borrow_column(0).unwrap(),
    ] {
        let column = matrix.normalize_column(0, raw);
        assert_eq!(column.dot(&x), expected);
        assert_eq!(column.dot_with_sum(&x, f64::INFINITY), expected);
        assert_eq!(column.weighted_dot(&x, &vec![1.; 2]), expected);
    }
}

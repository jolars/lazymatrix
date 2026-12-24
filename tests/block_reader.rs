use lazymatrix::{BlockLayout, DenseBlock, MatrixShape};

#[test]
fn packed_blocks_expose_dimensions_and_values() {
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let block = DenseBlock::new(&values, 2, 3);
    assert_eq!((block.nrows(), block.ncols()), (2, 3));
    assert_eq!(block.values(), &values);
    assert_eq!(block.get(1, 2), 6.0);
    assert!(DenseBlock::<f64>::new(&[], 0, 3).values().is_empty());
}

#[test]
#[should_panic(expected = "block dimensions")]
fn block_dimensions_must_match_values() {
    DenseBlock::new(&[1.0], 2, 3);
}

#[test]
#[should_panic(expected = "block dimensions overflow")]
fn block_dimensions_cannot_overflow() {
    DenseBlock::<f64>::new(&[], usize::MAX, 2);
}

#[test]
#[should_panic(expected = "block index")]
fn block_index_checks_each_dimension() {
    DenseBlock::new(&[1.0, 2.0, 3.0, 4.0], 2, 2).get(0, 2);
}

#[test]
fn offsets_follow_the_packed_layout() {
    let values = [1., 2., 3., 4., 5., 6.];
    let rows = DenseBlock::new(&values, 2, 3);
    let columns = DenseBlock::with_layout(&values, 2, 3, BlockLayout::ColumnMajor);
    assert_eq!(rows.layout(), BlockLayout::RowMajor);
    assert_eq!(rows.coordinates(3), (1, 0));
    assert_eq!(columns.coordinates(3), (1, 1));
    for block in [rows, columns] {
        for (k, &value) in values.iter().enumerate() {
            let (i, j) = block.coordinates(k);
            assert_eq!(block.get(i, j), value);
        }
    }
}

#[test]
#[should_panic(expected = "block offset")]
fn empty_blocks_have_no_coordinates() {
    DenseBlock::<f64>::with_layout(&[], 0, 3, BlockLayout::ColumnMajor).coordinates(0);
}

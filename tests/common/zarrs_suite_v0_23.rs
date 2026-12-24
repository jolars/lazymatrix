use crate::backend_aliases::zarrs_compat_v0_23 as compat;

#[path = "zarrs.rs"]
mod tests;

#[test]
fn full_scans_skip_rectilinear_chunks_beyond_the_array() {
    use compat::zarrs::{
        array::ArrayBuilder,
        storage::{WritableStorageTraits, store::MemoryStore},
    };
    use lazymatrix::{ColumnStats, MatVec, MatrixTraversal, ZarrMatrix};
    use std::sync::Arc;

    let store = Arc::new(MemoryStore::new());
    let grid =
        r#"{"name":"rectilinear","configuration":{"kind":"inline","chunk_shapes":[[4,4,4],1]}}"#;
    let array = ArrayBuilder::new(vec![6, 1], grid, compat::float64(), 7.0_f64)
        .build(store.clone(), "/matrix")
        .unwrap();
    // The third chunk is wholly outside the array. Its corrupt bytes must
    // never reach the decoder, even when scanning the entire logical matrix.
    store
        .set(&array.chunk_key(&[2, 0]), vec![1, 2, 3].into())
        .unwrap();
    let matrix = ZarrMatrix::<_, f64>::try_new(array).unwrap();
    let mut entries = Vec::new();
    matrix
        .for_each_entry(0..6, 0..1, |i, j, v| entries.push((i, j, v)))
        .unwrap();
    assert_eq!(entries, (0..6).map(|i| (i, 0, 7.)).collect::<Vec<_>>());
    assert_eq!(matrix.col_means().unwrap(), [7.]);
    assert_eq!(matrix.matvec(&vec![1.]).unwrap(), [7.; 6]);
}

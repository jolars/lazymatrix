# Reading packed columns from a warm file

Run the benchmark from the repository root. On Linux, replace CPU 4 with an
available core.

```sh
taskset -c 4 cargo bench --locked --features mmap --bench binary_mmap
```

The benchmark writes a private 40000 by 1024 column-major matrix of
little-endian doubles (312.5 MiB). Each reader copies the entire payload into a
reusable buffer, either eight consecutive columns at a time or one column at a
time in a fixed permutation. An untimed warmup checks every value. Eight timed
rounds alternate reader order and exclude opening the file and creating the
mapping.

Times below are median milliseconds per pass with ranges on a Ryzen 7 8700G
running Linux, CPU 4, Rust 1.100.1, and memmap2 0.9.12.

  | Access           | File reads          | Read-only mapping |
  | ---------------- | ------------------: | ----------------: |
  | Sequential scan  | 15.21 (14.78–15.66) |  7.79 (7.64–7.90) |
  | Permuted columns | 13.84 (13.55–14.14) |  9.67 (9.62–9.74) |

These results measure a warm page cache. Both readers return blocks in the
caller's buffer. Mapping requires the backing file to remain unchanged for the
entire lifetime of the mapping.

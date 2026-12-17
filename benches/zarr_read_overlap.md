# Overlapping computation with Zarr reads

The [harness](zarr_read_overlap.rs) times scans of an existing filesystem
Zarr array. The [runner](zarr_read_overlap.py) alternates executables and
policies, checks that their result hashes agree, and records elapsed time,
peak process RSS, and storage read bytes. Fixture creation, opening the array,
and allocating input and output buffers happen before the timer. The vector
and batched products use supplied column centers and scales. The selected
product takes rows `3..nrows / 4 + 5` and columns `5..ncols - 3` from the fitted
operator. Standardization fits a mean and standard deviation in two scans.

## Reproduction

Build the executable with Rust 1.98.1 and the locked zarrs 0.23.14 release.
The baseline uses the same harness on `e54950a`, before the scan changes.

```sh
cargo bench --locked --features zarrs,parallel --bench zarr_read_overlap --no-run
```

Set `BENCH` to the executable printed by Cargo and `BASELINE` to the executable
built with the baseline library. Use a fresh directory for each fixture.

```sh
mkdir -p target/zarr-overlap
"$BENCH" make target/zarr-overlap/raw bytes 65539 509 512 256
"$BENCH" make target/zarr-overlap/gzip gzip 32771 509 512 256
"$BENCH" make target/zarr-overlap/sharded shard 32771 509 2048 256
"$BENCH" make target/zarr-overlap/threshold bytes 2048 128 256 128
python3 benches/zarr_read_overlap.py target/zarr-overlap/raw \
  vector batch transpose_batch selected standardize --cold --memory-max 192M \
  --variant baseline "$BASELINE" serial --variant serial "$BENCH" serial \
  --variant overlap "$BENCH" auto
```

Omit `--cold --memory-max` for warm scans. The measurements used seven
interleaved samples per case, on four physical cores of an AMD Ryzen 9 7900
(CPUs 4–7), with the fixture on ext4 over NVMe. The batched products have 16
responses. The sharded array uses 4 MiB outer shards with gzip-compressed
128 × 128 inner chunks. Missing chunks use a fill value of 2.5. Edge chunks
have padding outside the logical dimensions.

The raw fixture occupied 255 MiB on disk, above the 192 MiB cgroup memory
limit with swap disabled. Before each cold run, the runner syncs and evicts
only fixture files with `POSIX_FADV_DONTNEED`. Kernel read counters confirm
that full single scans fetched 255 MiB and the selected scan fetched 65 MiB.
Warm runs use the host's unrestricted page cache. Peak process RSS comes from
`VmHWM` and excludes the kernel page cache.

## Cold filesystem results

Times are median milliseconds with sample minima and maxima in brackets.
The table also reports median storage reads and peak process RSS in MiB.

| Operation | Baseline serial | New serial | Overlap | Read | Serial RSS | Overlap RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward vector | 551.8 [503.6–786.9] | 625.4 [509.1–833.5] | 366.7 [323.6–410.5] | 255 | 10.4 | 11.3 |
| Forward batch | 1122.7 [947.8–1240.9] | 1081.0 [956.4–1423.4] | 574.8 [520.1–673.5] | 255 | 17.0 | 18.8 |
| Transpose batch | 598.5 [593.7–630.2] | 593.1 [588.0–638.0] | 333.4 [323.4–341.8] | 255 | 17.8 | 18.8 |
| Selected forward vector | 128.9 [121.5–134.7] | 125.0 [121.3–138.2] | 82.6 [80.8–97.7] | 65 | 10.0 | 10.3 |
| Standardize | 955.2 [944.5–987.0] | 984.7 [968.4–1100.4] | 679.5 [649.4–703.6] | 510 | 9.7 | 10.8 |

The cold forward scan delivered 695 MiB/s with overlap and
462 MiB/s with the baseline. Both fetched the same storage bytes.
The cold serial vector timings varied across samples. The warm serial medians
were within 5 ms on the same fixture.

## Warm filesystem results

The warm scans had zero median storage reads for every case. Times use the
same median and sample range as the cold table.

| Storage | Operation | Baseline serial | New serial | Overlap |
| --- | --- | ---: | ---: | ---: |
| Raw | Forward vector | 242.2 [237.1–307.2] | 247.1 [246.0–258.4] | 83.8 [81.8–162.5] |
| Raw | Forward batch | 695.2 [680.0–718.9] | 712.8 [704.8–720.9] | 528.8 [522.2–574.1] |
| Raw | Transpose batch | 339.4 [331.1–347.8] | 335.6 [332.6–341.9] | 181.5 [165.8–254.4] |
| Raw | Selected forward vector | 63.1 [57.6–64.9] | 60.4 [59.2–65.3] | 22.6 [22.2–59.4] |
| Raw | Standardize | 392.7 [374.6–433.6] | 409.5 [394.8–425.2] | 111.1 [98.8–125.1] |
| Gzip | Forward vector | 480.0 [474.8–485.8] | 486.3 [475.6–489.8] | 322.7 [312.8–324.4] |
| Gzip | Forward batch | 693.8 [690.9–702.0] | 696.1 [689.7–699.9] | 320.6 [316.8–322.5] |
| Gzip | Transpose batch | 523.5 [517.3–528.0] | 526.6 [520.8–529.6] | 321.9 [312.3–326.7] |
| Gzip | Selected forward vector | 123.7 [120.3–124.4] | 120.6 [119.8–123.8] | 83.7 [82.9–85.4] |
| Gzip | Standardize | 900.4 [898.4–917.6] | 932.3 [923.1–935.6] | 637.2 [632.3–655.8] |
| Gzip shards | Forward vector | 493.5 [484.8–495.7] | 489.0 [474.2–496.7] | 366.0 [358.8–379.7] |
| Gzip shards | Forward batch | 717.9 [709.5–725.3] | 723.6 [702.0–727.9] | 389.9 [375.2–400.2] |
| Gzip shards | Transpose batch | 536.4 [524.2–578.5] | 531.6 [519.6–550.0] | 372.3 [366.3–380.2] |
| Gzip shards | Selected forward vector | 138.6 [136.6–139.6] | 138.3 [134.7–142.1] | 109.4 [104.1–112.9] |
| Gzip shards | Standardize | 969.3 [928.4–980.5] | 968.9 [947.0–1002.0] | 731.6 [708.1–737.1] |

The warm sharded forward scan used 23.1 MiB peak process RSS with overlap
and 22.6 MiB with the new serial kernel. On the 2 MiB raw fixture at the
overlap cutoff, the forward scan took 1.01 ms with overlap and
1.56 ms serial.

## Scheduling and workspace

With `parallel`, a scan can start a scoped reader after checking the selected
chunk metadata. The cutoff is at least eight intersecting chunks, 262,144
selected cells, and 256 KiB to 8 MiB of decoded data per storage chunk,
including padding and outer shards. Scans started on a Rayon worker and scans
configured with `Execution::serial()` read on the calling thread.

The reader finishes each read and decode before starting another. A rendezvous
channel hands chunks to the caller in scan order and holds no queue. The caller
can process one decoded chunk while the reader works on the next. At most
16 MiB of decoded chunks are live on this path, plus one codec's scratch and
the operation's own working buffers. A larger chunk uses the single-buffer
path, whose workspace still depends on that chunk and its codecs.

Products clip each chunk to the selection after decoding, retaining fill
values and excluding edge padding. A read error ends the scan at that chunk
and reaches the caller after earlier chunks have been processed. The transpose
batch kernel reuses each row's response coefficients within a fixed panel of
16. Forward batches accumulate a row segment in the same-sized panel before
writing it back. Each output entry keeps its original accumulation order.

# MiniVec — Pure-Java Vector Similarity Search Engine

An in-memory vector similarity search engine built from scratch in **Java 24** with zero external ML/vector libraries, benchmarked on **SIFT1M** (1,000,000 128-D float vectors).

## Recall vs. Latency Trade-Off Curve
![MiniVec SIFT1M Benchmark](benchmark.png)

## Architecture & Core Components
- **`VectorIO.java`**: Zero-overhead little-endian binary parser (`java.nio.channels.FileChannel` + `ByteBuffer`) for `.fvecs` and `.ivecs` datasets with dimension/alignment guards, packing vectors into contiguous 1D primitive arrays for sequential CPU cache locality and minimal GC overhead.
- **`FlatIndex.java`**: Exact brute-force nearest-neighbor search using squared Euclidean (L2) distance and a bounded $O(N \log k)$ max-heap (`PriorityQueue`).
- **`KMeans.java`**: Lloyd's clustering algorithm (`nlist = 256` clusters) using `double`-precision accumulators and empty-cluster re-seeding to partition 1M vectors cleanly.
- **`IVFFlatIndex.java`**: Inverted File Index storing contiguous per-cluster posting lists; prunes >93% of distance calculations at query time via coarse centroid routing (`nprobe`).
- **`IVFSQ8Index.java`**: 8-bit Scalar Quantization compressing `float32` vectors to `uint8` codes (**4.00x memory reduction**: `488.3 MB -> 122.1 MB`) with Asymmetric Distance Computation (ADC) lookup tables.
- **`Benchmark.java` & `Recall.java`**: JIT-warmed benchmark harness reporting nearest-rank `p50`/`p95` latencies and **Tie-Aware Recall@10** (`hit.dist <= threshold`, avoiding false penalties on equidistant integer vectors).

## SIFT1M Benchmark Results (`k = 10`, 1M Base Vectors, 256 Clusters)

| Index | Configuration | Vector Payload RAM | Tie-Aware Recall@10 | p50 Latency | p95 Latency | Speedup (p50) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Flat (Exact)** | Brute-force | 488.3 MB | **1.0000** | 43.83 ms | 46.73 ms | 1.0× |
| **IVF-Flat** | `nprobe=4` | 488.3 MB | 0.8186 | 0.85 ms | 1.30 ms | 51.6× |
| **IVF-Flat** | `nprobe=8` | 488.3 MB | **0.9305** | **1.69 ms** | **2.34 ms** | **25.9×** |
| **IVF-Flat** | `nprobe=16` | 488.3 MB | **0.9825** | **3.38 ms** | **4.54 ms** | **13.0×** |
| **IVF-SQ8** | `nprobe=8` | **122.1 MB (4×)** | 0.8820 | 2.56 ms | 3.68 ms | 17.1× |
| **IVF-SQ8** | `nprobe=16` | **122.1 MB (4×)** | **0.9308** | **4.94 ms** | **6.37 ms** | **8.9×** |
| **IVF-SQ8** | `nprobe=32` | **122.1 MB (4×)** | **0.9447** | 9.95 ms | 36.01 ms | 4.4× |

## Key Engineering Takeaways
1. **Recall–Latency Tradeoff:** `IVF-Flat` with `nprobe=16` achieves **98.25% Recall@10** at **3.38 ms p50** (a **13× speedup** over exact brute-force search).
2. **Memory–Compute Tradeoff (SQ8):** Quantizing `float32` to `uint8` cuts vector payload RAM by **4.00×** (`488.3 MB -> 122.1 MB`) while preserving **93.08% Recall@10** (`nprobe=16`). On the JVM without explicit SIMD gather instructions, ADC table lookups (`lut[j][code]`) trade slightly higher per-vector latency for 4× memory density compared to C2 auto-vectorized `float[]` arithmetic in `IVF-Flat`.

## How to Run
1. Download SIFT1M (`sift_base.fvecs`, `sift_query.fvecs`, `sift_groundtruth.ivecs`) into `data/sift/`.
2. Compile and run with a 3 GB JVM heap:
```bash
javac -d out src/*.java
java -Xmx3g -cp out Benchmark
## Recall vs. Latency Trade-Off Curve
![MiniVec SIFT1M Benchmark](benchmark.png)


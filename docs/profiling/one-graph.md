# Can LIC-TCM run in one launch?

**One host graph submission works.** In a warmed 1024 × 1024 FP16 round trip, Nsight Systems recorded one `cudaGraphLaunch`, one input copy and one stream synchronization. The graph executed 4,789 GPU kernels in 219.27 ms, with 25 GPU copy activities taking 3.34 ms. Six host callbacks handled entropy coding. This keeps cuDNN, the FP16 rounding boundaries and the existing serialized streams. A monolithic device kernel for the entire network would require reimplementing the convolutions, normalization, attention and serial entropy dependencies together.

The [one-graph experiment](../../scripts/profile_one_graph.py) makes all CPU decisions on pinned arrays via `cudaLaunchHostFunc`. One callback encodes both streams and reconstructs the hyperprior. Five decode the main-latent slices in order. They never call CUDA. The host waits at the end before consuming results. The ordinary [batch path](batch.md) uses one graph replay per encode and seven per decode, with opportunities to overlap work across tiles.

| Sorted crop | Separate graphs (ms) | Single graph (ms) |
|---|---:|---:|
| 0 | 247.959 | 250.101 |
| 1 | 253.516 | 255.864 |
| 2 | 253.351 | 253.994 |
| 3 | 249.229 | 249.872 |
| 4 | 247.336 | 247.786 |
| 5 | 256.051 | 258.265 |
| 6 | 249.684 | 250.708 |
| 7 | 250.653 | 251.579 |
| **Median** | **250.17** | **251.14** |

Both configurations matched the existing FP16 entropy bytes and reconstructed tensors on all eight crops. Each row times a single warmed round trip, with the separate graphs run first. The 0.97 ms median difference does not show a benefit from reducing host launches. The single graph remains experimental. It also serializes work that the production batch pipeline overlaps.

## CPU rANS improvement

The batch encoder now uses precomputed integer reciprocals for the main stream. For frequency `f > 1`, choose `k = ceil(log2(f)) - 1` and `m = ceil(2^(64+k) / f)`. After renormalization the state is below 2^63. The upward error in the scaled quotient is less than `1 / 2^(k+1) <= 1/f`. The high 64 bits of `state * m` shifted right by `k` therefore give exactly the same floor quotient as integer division. Frequency 1 uses the state itself. No floating-point estimate enters the entropy coder.

On the eight original crops this reduced one CPU worker's main-stream encoding from roughly 18.6 to 11.7 ms per tile. The [full rerun](reciprocal.csv) compared five warmed iterations after one warmup per mode, following the [batch methodology](batch.md#measurements). At batch size eight, the eager FP16 median was 342.93 ms/tile and the fused path took **224.50 ms/tile** (1.53×). At batch size one the corresponding measurements were 340.67 and **248.31 ms**. Every stream and tensor matched. With multiple tiles, most CPU encoding already overlaps GPU execution.

I also re-encoded the [eight full images](batch-files.csv) with the new CPU path. The CLI processed 111 tiles in 14.543 seconds. All eight containers matched the saved FP16 service files byte for byte.

## Single CUDA kernel for rANS

The [GPU experiment](../../scripts/profile_gpu_ans.py) implements the entire main-latent entropy encode in one kernel launch. One CUDA block handles each independent tile. All 256 lanes prepare frequencies, bypass values and reciprocals in shared memory. One lane advances the ordered 64-bit state and writes the original stream format. This stage starts with quantized symbols and indexes already available. It excludes the neural network and side stream.

| Streams in one launch | One CPU worker ms/stream | GPU kernel ms/stream | GPU with output copy ms/stream | Equal streams |
|---|---:|---:|---:|---:|
| 1 | 12.009 | 79.733 | 79.828 | 1/1 |
| 8 | 11.963 | 10.152 | 10.197 | 8/8 |
| 32 | 12.042 | 2.542 | 2.572 | 32/32 |
| 64 | 12.077 | 1.279 | 1.307 | 64/64 |

The 64-stream result is 9.24× faster than one CPU worker for this operation. Each batch uses a prefix of the first 64 distinct tile positions in sorted image order, on a 1024-pixel grid with black fill at edges. The experiment keeps the inputs resident on each processor and times five repetitions after a warmup. The CPU timing includes materializing bytes. CUDA events measure the kernel, and the GPU wall measurement includes launch, synchronization, offsets and copying every finished stream into host bytes. Output equality is checked against the division-based reference. A 64-stream launch takes about 84 ms total, so the throughput gain depends on queue depth.

The regular batch encoder keeps CPU rANS because it can encode one tile during the next tile's GPU analysis. Gathering 64 GPU inputs requires retaining extra buffers and waiting for the batch. The isolated stage result cannot be multiplied into the full codec speedup.

## Reproduction

Use the [same environment and images](README.md#reproduce-the-measurements). The graph experiment uses Linux and CUDA 13. The standalone CUDA kernel additionally requires CuPy for the active CUDA toolkit.

```bash
weights=tcm_n128_005_art_antismooth.pth
python scripts/profile_one_graph.py "$weights" images
python scripts/profile_gpu_ans.py "$weights" images --limit 64
python scripts/profile_batch.py "$weights" images --repeat 5

nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    --export=sqlite -o onegraph python scripts/profile_one_graph.py "$weights" images --trace
```

In the exported SQLite database, join `CUPTI_ACTIVITY_KIND_RUNTIME.nameId` to `StringIds.id` and count calls by name. Group `CUPTI_ACTIVITY_KIND_KERNEL` by `graphId` to distinguish a graph replay from an individual device kernel.

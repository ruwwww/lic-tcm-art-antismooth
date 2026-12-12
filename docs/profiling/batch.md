# FP16 batch compression on the RTX 5060 Ti

The [latest fused transforms](fusion.md) take **183.95 ms per tile** for encode and decode at batch size eight. The [preceding experiment](one-graph.md) measured 224.50 ms after optimizing CPU rANS and also covers single-graph submission and GPU entropy coding. The measurements below describe the initial batch implementation.

The optimized path processed one 1024 × 1024 tile in **225.55 ms** on average within a batch of eight (median across five batches). The original FP16 path took **342.79 ms** in the same run. This gives **1.52× throughput** and **215.1 ms per megapixel**. A single warmed tile took **255.14 ms** with the new path. The same N128 artwork checkpoint was used throughout.

## Run on folders

After [installing the dependencies](../../README.md#quick-start), use the following commands from the repository root.

```bash
weights=tcm_n128_005_art_antismooth.pth
python scripts/batch_tcm.py encode images packed --checkpoint "$weights"
python scripts/batch_tcm.py decode packed restored --checkpoint "$weights"
```

The [CLI](../../scripts/batch_tcm.py) accepts PNG, JPEG and WebP inputs. It writes one demo-compatible container per image. For example, `images/set/a.jpg` becomes `packed/set/a.jpg.tcm` and decodes to `restored/set/a.jpg.tcm.png`. Repeating the command skips existing outputs by path. Use a separate destination or `--overwrite` if the inputs or weights changed. Completed files appear via atomic rename. The processing group closes after 16 images or after reaching 24 million pixels, whichever comes first. A single large image can exceed this threshold. Two host workers write the results while the GPU processes the next group.

The service converts to RGB, uses 1024-pixel tiles when the longer side exceeds 1536 pixels and pads each dimension to a multiple of 512 by replicating edge pixels. The batch CLI follows those rules, groups equal padded shapes together, then puts their streams back in raster order. Alpha and metadata are discarded. Use the same weights and precision at both ends. For the original model operations inside CUDA Graphs, pass `--no-fusion`.

## Reuse a session

```python
import torch
from models import TCM
from models.batch import TileCodec

model = TCM().cuda().eval()
model.load_checkpoint("tcm_n128_005_art_antismooth.pth")
model.update(force=True)
model.enable_mixed_transforms(torch.float16)

codec = TileCodec(model, size=(1024, 1024))
# Each input is one float32 RGB tensor [1, 3, 1024, 1024] in [0, 1].
# Pass an iterable of tiles. Each result has independent strings and shape.
streams = list(codec.compress_many(tiles))
for image in codec.decompress_many(streams):
    consume(image)  # float32 CUDA tensor with padding still present
```

For large datasets, consume the iterators in bounded groups as in the CLI. The [session](../../models/batch.py) captures fixed addresses on the active CUDA device. Use one stream and one iterator at a time. Create a session per padded shape. Rebuild after changing weights or CDF tables. The first call includes graph capture and may compile kernels. The session keeps graph buffers allocated between calls.

### What changed

- The encoder quantizes the hyperprior once and reconstructs it on the GPU directly from its integer symbols. A CUDA event signals that pinned host buffers are ready. While a worker writes both rANS streams, the GPU can process the next tile.
- Each decoder has a separate rANS state. Pairs of tiles alternate between CPU decoding and CUDA graphs for slice prediction. Within a tile all five slices keep their original dependencies. A 16-bit inverse CDF lookup replaces repeated binary searches for the main latent.
- The [fused image transforms](../../models/fused_transforms.py) keep pixel shuffle in channels-last layout, combine bias with activation or residual addition and merge the two branches of the transformer blocks. The [attention kernel](../../models/window_attention.py) addresses shifted windows in the original image grid. Convolutions still use cuDNN. The entropy model stays in FP32.

## Measurements

| Mode | Tiles | Encode ms/tile | Decode ms/tile | Round trip ms/tile | Speedup | Warm peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Existing FP16 | 8 | 166.49 | 176.20 | 342.79 | 1.00× | 1,590 |
| Graphs and entropy pipeline | 8 | 130.62 | 138.71 | 269.18 | 1.27× | 1,078 |
| Graphs, pipeline and fusion | 8 | 112.29 | 113.17 | 225.55 | 1.52× | 1,078 |
| Existing FP16 | 1 | 166.94 | 174.53 | 341.41 | 1.00× | 1,590 |
| Graphs and entropy pipeline | 1 | 147.46 | 150.93 | 298.31 | 1.14× | 994 |
| Graphs, pipeline and fusion | 1 | 129.55 | 125.60 | 255.14 | 1.34× | 994 |

Run [the benchmark](../../scripts/profile_batch.py) on the [same machine and software stack](README.md#reproduce-the-measurements).

```bash
python scripts/profile_batch.py "$weights" images --limit 8 --repeat 5
```

The [raw runs](batch.csv) use the top left 1024 × 1024 crop of the first eight sorted images, with PIL filling out-of-bounds pixels with black. The single-tile run uses the first crop. Timers include synchronization, actual entropy coding and decoding. Inputs are resident on the GPU. The benchmark excludes image loading, quality metrics and file writing. It runs existing FP16, graphs and fusion in sequence. Medians exclude run 0 and are computed independently per column. Batches contain different inputs and each iteration recomputes every stream. There is no result cache. Peak memory is PyTorch allocated memory. Capture peaked at 2,255 MiB for the fused run. Warm peak excludes unused allocator reservations.

**Output fidelity.** Each measured crop produced equal entropy bytes, shape and decoded tensor values relative to ordinary FP16. In the [full image run](batch-files.csv), all eight serialized containers matched the saved FP16 service files byte for byte. All eight RGB SHA-256 prefixes matched the prior 16-character records. This evidence covers the recorded checkpoint, inputs and machine. Different kernel selection or software can change floating-point behavior.

The directory commands processed **111 tiles across 100.2 MP** in 14.604 s for encoding and 16.036 s for decoding. This includes folder processing, first use of each graph, loading images and writing containers or PNGs after model initialization. The CLI omits the service's quality metrics and UI. The separate [original service measurements](README.md#service-results) include those metrics, so the two runs do not provide a direct speedup ratio.

### Remaining GPU work

Nsight Systems 2025.5.2 recorded 4,789 launches and **219.32 ms of kernel activity per tile** on one stream over two tiles. The [kernel summary](batch-kernels.csv) groups CUDA graph nodes by short name. Several unrelated kernels can share a short name. The four largest FP16 convolutions together still occupied 24.38 ms per tile. The [original hardware profile](README.md#hardware-counters) measured about 99% Tensor Core activity on these operations. A 100× improvement on the original 351 ms reference requires a complete round trip in 3.51 ms. The four convolutions alone take about seven times that budget. This run falls short of the 100× target.

To inspect the graph nodes, use `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none --export=sqlite` with a session as above. Warm up using two complete encode and decode passes on the first two crops. Call `torch.cuda.cudart().cudaProfilerStart()` before the third pass and `torch.cuda.cudart().cudaProfilerStop()` after it. Synchronize at stage boundaries. Divide the sum of GPU kernel durations by two. Profiler overhead affects host wall times.

## INT8 ConvRot experiment

Comfy Kitchen 0.2.38 provides an INT8 linear operation with group-wise rotation. The [experimental script](../../scripts/profile_convrot.py) uses group size 256, row-wise INT8 weight scales, dynamic activation quantization and FP16 outputs. It modifies only the model instance in that process. The batch CLI keeps FP16. Comfy Kitchen is optional and only needed for this experiment.

| Sampled layer | FP16 ms | ConvRot INT8 ms |
|---|---:|---:|
| `g_a.0.conv2`, 3×3 with explicit patch extraction for INT8 | 6.84 | 13.44 |
| `g_a.1.conv1_1`, 1×1 | 2.48 | 2.24 |
| `g_a.1.trans_block.mlp.2`, linear | 0.82 | 1.88 |

Layer numbers are median CUDA event times for ten calls after three warmups, using real activations from the first crop. Weight preparation is excluded. The 3×3 measurement includes materializing the rows of pixels for the linear operator. It does not measure a native INT8 convolution.

| Substitution in both image transforms | FP16 ms/tile | INT8 ms/tile | Identical streams | Identical tensors |
|---|---:|---:|---:|---:|
| First 1×1 projection of each ConvTransBlock | 224.85 | 224.53 | 0/8 | 0/8 |
| Same projections plus the last MLP linear layers | 224.53 | 230.18 | 0/8 | 0/8 |

Each comparison sums the median encode and decode times from three warm batches. The 0.32 ms difference for pointwise projections is too small to establish a repeatable gain. Between 25.0% and 88.9% of RGB pixels changed by at least one code value in that run. The combined substitution slowed the codec. Both variants failed the exact FP16 output requirement. See [per-crop bytes, PSNR and differences](convrot.txt).

```bash
python scripts/profile_convrot.py "$weights" images --mode layers
python scripts/profile_convrot.py "$weights" images --mode pointwise
python scripts/profile_convrot.py "$weights" images --mode both
```

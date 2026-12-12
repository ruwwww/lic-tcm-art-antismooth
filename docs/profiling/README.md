# LIC-TCM hardware profile on the RTX 5060 Ti

See the [subsequent FP16 batch profile](batch.md) for CUDA Graphs, fused kernels and the directory compressor.

Measured on 12 December 2026 with the optimized [TCM implementation](../../models/tcm.py) at `c51bb8a`. The fastest configuration had a median 1024 × 1024 round trip of **351 ms** with mixed FP16 transforms, Triton attention and Numba rANS. The same optimized codec with FP32 transforms took **667 ms**. For the eight full images, the FP16 service took **59.12 s** versus **113.18 s** for the original service (1.91×). These results are far short of 1000×.

**Choose FP32 for matching previous outputs.** Both recorded hashes matched the original for all eight images in optimized FP32. FP16 changed every stream and RGB hash. If those differences are acceptable, use FP16 for inference. Use BF16 selectively for decoder training. It gave little speedup in our small full-model training workload.

## What limits the codec

The image transforms account for **213.0 of 264.0 ms** of GPU kernel execution in the FP16 trace. Six blocks alone account for **162.3 ms**. Start with the high-resolution features in [the encoder and decoder](../../models/tcm.py), especially the decoder upsampling block `g_s.6` and its two neighbors.

| GPU kernel time per tile from Nsight Systems | FP32 (ms) | Mixed FP16 (ms) |
|---|---:|---:|
| All encode kernels | 272.89 | 126.70 |
| All decode kernels | 305.95 | 137.27 |
| Image analysis `g_a` | 247.12 | 100.83 |
| Image synthesis `g_s` | 280.93 | 112.17 |
| First three analysis blocks `g_a.0–2` | 196.20 | 75.84 |
| Synthesis blocks `g_s.6–8` | 222.95 | 86.50 |
| Window attention modules inside both transforms | 178.02 | 33.77 |
| GPU copy operations across both stages | 3.59 | 3.57 |

The module rows overlap with their parents. The attention row includes projections and window manipulation. The 12 fused Triton kernels themselves took 13.62 ms in total. These are GPU durations from one instrumented iteration per mode. Use the [repeated wall times](timings.csv) for user-visible latency.

### Hardware counters

Nsight Compute measured the following individual launches. DRAM and SM percentages are throughput relative to sustained peak. Tensor measures active Tensor Core pipe cycles relative to sustained peak. IDs refer to [counters.csv](counters.csv) within each capture.

| Capture and launch ID | Operation | ms | DRAM | SM | Tensor |
|---|---|---:|---:|---:|---:|
| codec32 #2 | `g_a.0.conv2` cuDNN TF32 | 12.41 | 9.9% | 96.1% | 96.1% |
| codec32 #19 | `g_a.2` attention score scaling | 5.58 | 87.2% | 1.8% | 0% |
| codec32 #20 | Relative bias add | 5.53 | 87.7% | 24.8% | 0% |
| codec32 #21 | Shifted window mask | 6.23 | 87.7% | 17.4% | 0% |
| codec32 #22 | Softmax | 5.54 | 87.6% | 22.4% | 0% |
| codecmix #1 | `g_a.0.conv2` cuDNN FP16 | 6.05 | 10.2% | 99.3% | 99.3% |
| codecmix #15 | `g_a.1` Triton attention | 3.02 | 51.2% | 12.9% | 11.6% |
| codecmix #17, #21, #30 | `g_s.6` three large convolutions, each | 6.05 | 7.8–10.2% | 99.3% | 99.3% |
| codecmix #19 | `g_s.6` copy kernel | 1.76 | 34.8% | 22.4% | 0% |
| codecmix #33 | `g_s.6` half-precision add | 1.95 | 46.9% | 14.1% | 0% |

**FP32 attention runs into DRAM bandwidth.** In `g_a.2`, a 512 × 512 feature map has 4,096 windows, 16 heads and 64 tokens per window. The attention score tensor alone occupies 1 GiB in FP32. Scaling, bias, masking and softmax take four passes totaling 22.88 ms in this one block. The [Triton kernel](../../models/window_attention.py) keeps scores on chip. Switching precision also changes layout and convolution selection. The controlled comparison below separates the benefit of enabling Triton within FP16.

**The heavy convolutions use the Tensor Cores nearly continuously.** Three convolutions in `g_s.6` account for about 18 ms of its 34.58 ms. Optimizing occupancy alone is unlikely to change them much. For a compatible decoder, first investigate the surrounding copies and additions. The two copy launches #19 and #32 spent about 89% of active warp cycles stalled on long scoreboard dependencies, meaning warps waited for outstanding memory operations. Inspect layout changes around pixel shuffle and the residual branch before attempting fusion. These counters alone cannot identify the specific stride or prove a speedup. Reducing convolution channels or resolution would change the model and require separate quality measurements.

### What the CPU contributes

| Warm codec configuration | Encode ms | Decode ms | Round trip ms | Peak MiB |
|---|---:|---:|---:|---:|
| Optimized FP32 with Numba | 315.35 | 352.18 | 667.49 | 2,970 |
| Mixed FP16 with Triton and Numba | 168.50 | 182.76 | 351.02 | 1,506 |
| Same FP16 with PyTorch attention | 204.26 | 218.31 | 422.71 | 1,907 |
| Same FP16 with CompressAI rANS | 232.01 | 282.96 | 514.47 | 1,506 |

Each column gives an independent median of ten synchronized runs after three warmups, except memory which is the peak allocated by PyTorch. The FP16 round trip ranged from 349.43 to 352.70 ms. Disabling Triton cost 71.69 ms. Switching the [array coder](../../models/array_ans.py) to CompressAI cost 163.45 ms including conversion to Python lists. These differences come from separate runs and should not be added.

A separate [CPU timing pass](cpu-ans.csv) timed the compiled main-latent rANS calls after the arrays reached the CPU. Encoding took 19.25 ms and the five sequential decode calls took 22.64 ms combined. Their joint median was **41.88 ms**, excluding copies, conversion, hyperprior coding and GPU predictions. Even eliminating all 41.88 ms would give at most about **1.14×** on a 351 ms round trip if everything else stayed fixed.

The FP16 trace recorded 93.91 ms inside host `cudaMemcpyAsync` calls and only 3.57 ms of GPU copy activity. Host calls can wait for preceding kernels. Assigning 94 ms to PCIe transfer would overstate the opportunity. For independent tiles, measure whether work on the next tile can overlap CPU coding before investing in a GPU coder. Keep slice dependencies and tile order intact.

## Training and fine-tuning

| Work per step, batch size 1 | FP32 median | BF16 median | Speedup | Peak MiB FP32 → BF16 |
|---|---:|---:|---:|---:|
| Full model, 256 × 256 | 204.66 ms | 198.69 ms | 1.03× | 2,643 → 2,397 |
| Decoder only, 512 × 512 | 296.03 ms | 205.11 ms | 1.44× | 4,430 → 3,795 |

**Full training is sensitive to CPU dispatch at this batch size.** The BF16 trace issued 8,791 kernels in 270.28 ms of instrumented wall time. Kernels occupied 76.19 ms on the single stream, copies 1.20 ms and memsets 0.23 ms. Host kernel launch APIs consumed 47.04 ms, overlapping GPU work. FP32 used 103.98 ms of kernels over 8,485 launches. The 27.80 ms reduction in GPU work translated into just 5.97 ms less unprofiled wall time. The trace includes profiler overhead and cannot assign every gap to a particular Python function. Try larger batches or capture a fixed-shape step with CUDA Graphs and compare images per second. The largest sampled fused Adam launch was bandwidth limited (trainmix #10, 87.7% DRAM, 5.5% SM), but all multi-tensor kernels together took only 7.91 ms.

**For decoder fine-tuning, backward is the largest stage.** GPU kernel times from [timeline.csv](timeline.csv) show where to focus.

| Stage | FP32 ms | Mixed BF16 ms |
|---|---:|---:|
| Frozen encoder and latent reconstruction | 61.63 | 37.11 |
| Trainable synthesis transform | 64.88 | 38.97 |
| Perceptual, frequency, pixel and edge losses | 28.66 | 28.64 |
| Backward through losses and decoder | 126.74 | 86.35 |
| Gradient clipping and optimizer | 2.11 | 2.10 |

Backward took 45% of BF16 kernel time. Two sampled softmax backward kernels reached 89.8–90.1% DRAM throughput (decodermix #0–1). All softmax backward launches cost only 4.59 ms. Profile convolution gradients and perceptual loss gradients separately before replacing any one backward kernel. The inference-only Triton path requires FP16 and disabled gradients.

The full step uses [train.py](../../train.py), seed 42, random initialization, MSE rate–distortion loss with λ = 0.05, Adam and the auxiliary optimizer, including one in-memory loader batch and logging. The decoder benchmark implements the local optimized recipe in [capture.py](capture.py) with the original N128 λ = 0.05 weights, a resident input, frozen latent computation, fused AdamW and the artwork losses. It skips unused probability estimates, data scanning, validation, scheduling and saving. The [published artwork trainer](../../scripts/finetune_tcm_art.py) has a different loop. These short runs measure step cost only. They do not establish convergence, final quality or dataset throughput.

## Service results

The [per-image service measurements](service.csv) cover one sorted pass of eight images from 1.2 to 44 MP per configuration. The benchmark called the local service callback directly after import. Wall time includes opening the image, tiling, coding, reconstruction, quality metrics and writing the container. It excludes model loading, Gradio, network transfer and queueing. Each run includes its first call. No repeated service latency distribution is available.

| Service | Wall s | Encode s | Decode s | Other s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 113.18 | 41.07 | 48.88 | 23.23 | 6,379 |
| Optimized FP32 | 92.47 | 34.75 | 35.50 | 22.22 | 4,372 |
| Optimized mixed FP16 | 59.12 | 18.13 | 18.15 | 22.84 | 2,229 |

The original service used the artwork app from `dbf9a8f` with backbone `6c6d7a3`. The optimized local service uses CPU checkpoint staging, tile-wise metrics and RGB assembly in addition to the optimized codec. [service.py](service.py) snapshots that callback with explicit paths and temporary outputs. The repository's [Gradio app](../../app.py) is a separate version. These totals cannot isolate a single code change.

- Optimized FP32 saved 20.72 s overall. The two largest images saved 19.73 s together. Three smaller inputs were slower. One pass cannot distinguish initialization effects from run-to-run variation.
- FP16 cut peak allocation by 65% against original FP32. The codec itself sped up 2.48×, while overall speed improved 1.91×. About 39% of FP16 wall time fell outside encoding and decoding. Separately time image I/O, metrics and serialization before deciding which to change. Removing all codec work would still leave about 22.84 s.
- Optimized FP32 matched both 16-character SHA-256 prefixes for all eight serialized files and RGB reconstructions. All displayed quality metrics matched. With FP16, maximum absolute differences from the original displayed values were 0.01 dB PSNR, 0.0000 MS-SSIM, 0.0004 LPIPS-Alex, 0.0007 DISTS and 0.001 bits/pixel. These comparisons use rounded logs and truncated hashes on this sample only.

The service converts to RGB, uses 1024-pixel tiles above a 1536-pixel long edge and pads to multiples of 512. Reported size counts entropy bytes plus 8 bytes per tile, while file hashes include the serialized container. Codec times in the original logs were rounded to 0.01 s per image. The Other column is wall time minus the two codec totals. Memory is peak allocated tensor memory, excluding the CUDA context, allocator reserve and other processes.

## Reproduce the measurements

The machine has a GeForce RTX 5060 Ti (16,311 MiB, compute capability 12.0), an eight-core Intel i7-9700F and driver 580.126.09. The profiling environment used Python 3.11.14, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, CompressAI 1.2.8, NumPy 1.26.4, Triton 3.7.1, Numba 0.61.0, timm 1.0.24, einops 0.8.0, DISTS-pytorch 0.1, lpips 0.1.4 and pytorch-msssim 1.0.0. FP32 denotes tensor storage and the default model path. cuDNN selected TF32 Tensor Core kernels for some convolutions.

Run from the repository root after the [quick start](../../README.md#quick-start). Supply the images and weights locally. The hardware runs used the top left crop of `danbooru_5028597_23394cd5c578b704bcca70b6b4216cc7.png` with four PyTorch CPU threads. Another image changes symbol statistics. The original inputs are listed in [service.csv](service.csv).

| File | SHA-256 |
|---|---|
| `tcm_n128_005_art_antismooth.pth` | `41f3b0f3f0aed5da1baa5cd77b265fd6438771ca6e20aa61f0001ad13e4e9469` |
| `tcm_n128_005.pth` | `7405d025e133e6441f7e6a0592659eb346fca47551639b3979671bdd0692a894` |

### Wall times

```bash
profile_dir=docs/profiling
samples=/path/to/samples
image="$samples/danbooru_5028597_23394cd5c578b704bcca70b6b4216cc7.png"
art=/path/to/tcm_n128_005_art_antismooth.pth
base=/path/to/tcm_n128_005.pth
codec=(python "$profile_dir/capture.py" codec "$image" --checkpoint "$art")
decoder=(python "$profile_dir/capture.py" decoder "$image" --checkpoint "$base")
training=(python "$profile_dir/capture.py" train "$image")

"${codec[@]}" --steps 10
"${codec[@]}" --mixed --steps 10
"${codec[@]}" --mixed --no-triton --steps 10
"${codec[@]}" --mixed --no-numba --steps 10
"${codec[@]}" --mixed --cpu-ans --steps 10
"${decoder[@]}" --steps 10
"${decoder[@]}" --mixed --steps 10
"${training[@]}" --steps 10
"${training[@]}" --mixed --steps 10
python "$profile_dir/service.py" "$art" "$samples"
python "$profile_dir/service.py" "$art" "$samples" --mixed
```

Each `sample` row prints iteration, wall milliseconds, running peak allocated MiB and, for the codec, encode and decode milliseconds. The CPU pass prints iteration followed by one encode and five decode durations in nanoseconds. In [timings.csv](timings.csv), `eager` disables Triton and `compressai` disables Numba. All work happens in memory except the service's temporary files. No training checkpoints are saved.

### Nsight captures

The following Bash commands use the variables above, Nsight Systems 2025.5.2 and Nsight Compute 2025.4.1. Use an empty output directory. Hardware counter access must be available on the GPU.

```bash
trace_dir=$(mktemp -d)
trace=(nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
       --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite)
"${trace[@]}" -o "$trace_dir/codec32" "${codec[@]}" --trace
"${trace[@]}" -o "$trace_dir/codecmix" "${codec[@]}" --mixed --trace
"${trace[@]}" -o "$trace_dir/decoder32" "${decoder[@]}" --trace
"${trace[@]}" -o "$trace_dir/decodermix" "${decoder[@]}" --mixed --trace
"${trace[@]}" -o "$trace_dir/train32" "${training[@]}" --trace
"${trace[@]}" -o "$trace_dir/trainmix" "${training[@]}" --mixed --trace
python "$profile_dir/timeline.py" "$trace_dir"/*.sqlite > "$trace_dir/timeline.csv"

metrics=$(python "$profile_dir/counters.py")
counter=(ncu --profile-from-start off --clock-control none --cache-control none
         --metrics "$metrics" --csv --page raw --print-units base)
"${counter[@]}" --log-file "$trace_dir/codec32-ncu.csv" --nvtx \
  --nvtx-include 'g_a.0.conv2/' --nvtx-include 'g_a.2.trans_block.msa/' \
  "${codec[@]}" --trace
"${counter[@]}" --log-file "$trace_dir/codecmix-ncu.csv" --nvtx \
  --nvtx-include 'g_a.0/' --nvtx-include 'g_a.1.trans_block.msa/' --nvtx-include 'g_s.6/' \
  -k 'regex:^(Kernel|_attention|unrolled_elementwise_kernel|elementwise_kernel)$' \
  "${codec[@]}" --mixed --trace
"${counter[@]}" --log-file "$trace_dir/decodermix-ncu.csv" \
  --kernel-name softmax_warp_backward --launch-count 2 "${decoder[@]}" --mixed --trace
"${counter[@]}" --log-file "$trace_dir/trainmix-ncu.csv" \
  --kernel-name multi_tensor_apply_kernel "${training[@]}" --mixed --trace
python "$profile_dir/counters.py" "$trace_dir"/*-ncu.csv > "$trace_dir/counters.csv"
```

[The timeline extractor](timeline.py) joins CUDA activities to launch calls by correlation ID and assigns each to the enclosing NVTX ranges. The outer stages include autograd worker threads. Each capture uses one process, one stream and one measured iteration. Module times include nested kernels. Host durations can overlap GPU execution. Nsight Compute replays selected kernels separately with clocks and caches uncontrolled. Counters on very short launches can be noisy, including ratios above 100%. Kernel names and IDs can change with software versions. Use [the counter extractor](counters.py) to see the precise metric names. Never use replay wall times to estimate application throughput.

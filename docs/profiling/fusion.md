# Faster FP16 transforms on the RTX 5060 Ti

An eight-tile batch took **183.95 ms per 1024 × 1024 tile** for compression and decompression, or about **5.44 tiles per second** on one GPU. That is **1.82×** the throughput of eager FP16 measured in the same run and **18.1% less time** than the previous 224.50 ms batch result. A single warmed tile took **206.40 ms**. The checkpoint, entropy model and stream format stayed the same.

| Implementation | Tiles | Encode ms/tile | Decode ms/tile | Round trip ms/tile |
|---|---:|---:|---:|---:|
| [Previously published batch path](reciprocal.csv) | 8 | 111.27 | 113.16 | 224.50 |
| [With fused LayerNorm](normalization.csv) | 8 | 100.03 | 102.05 | 201.92 |
| [Current eager FP16](fusion.csv) | 8 | 163.03 | 172.18 | 335.13 |
| Current batch path | 8 | 89.16 | 94.73 | **183.95** |
| Current eager FP16 | 1 | 162.55 | 170.49 | 332.95 |
| Current batch path | 1 | 99.97 | 106.16 | **206.40** |

Each column reports an independent median of five warmed iterations. The [benchmark](../../scripts/profile_batch.py) uses the same eight GPU-resident crops and [timing procedure](batch.md#measurements) as before. It includes rANS coding and synchronization. Disk I/O, image loading, model initialization and graph capture are excluded. Peak PyTorch allocation for the fused path reached 2,127 MiB during setup and 1,078 MiB in the warm eight-tile run. The previous and intermediate rows come from separate runs. Scheduling attention heads together also benefits eager FP16.

## How the kernels changed

- [LayerNorm](../../models/layer_norm.py) assigns a warp to each 128-channel pixel. Each lane computes four samples in FP32, then exchanges Welford statistics with its peers in the same order as the [PyTorch CUDA implementation on this machine](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cuda/layer_norm_kernel.cu). The first normalization also adds bias and splits the convolution and attention branches. The second adds the attention residual. Each writes the next projection's FP16 input directly.
- [GDN and inverse GDN](../../models/fused_transforms.py) repeat a cheap bias addition in registers to avoid storing an extra activation. The encoder combines the reciprocal square root, multiplication and skip addition. The decoder folds the square root and residual into pixel shuffle. The encoder retains FP32 scaling and the decoder retains FP16 scaling.
- [Window attention](../../models/window_attention.py) launches adjacent heads for the same window together so they can share cache lines. Each head still runs its own dot products, mask and softmax.

## GPU evidence

The [single-graph capture procedure](one-graph.md#reproduction) isolates one warmed round trip on one stream. Nsight Systems measured the following kernel durations. The totals exclude copies, CPU callbacks and synchronization.

| Activity | Before (ms) | After (ms) |
|---|---:|---:|
| All kernels | 219.27 | 177.52 |
| Window attention | 15.53 | 6.20 |
| PyTorch LayerNorm | 14.65 | 1.54 |
| Fused LayerNorm including adjacent operations | 0 | 7.85 |
| `elementwise_kernel` and `vectorized_elementwise_kernel` | 47.73 | 23.06 |
| Four largest convolutions | 24.32 | 24.32 |

Kernel count fell from 4,789 to 4,681. Only the 24 LayerNorm calls in the image transforms were replaced. The remaining 100 PyTorch LayerNorm calls belong to the FP32 path. The fused row includes work previously counted under elementwise kernels. The graph still runs many independent GPU kernels with a single host submission.

The four largest convolutions still take 6.9 times the entire 3.51 ms budget for a 100× speedup over the original 351 ms profile. Further launch reductions alone cannot close that gap.

## Fidelity and reproduction

Use the [same environment and N128 checkpoint](README.md#reproduce-the-measurements). Run both scripts from the repository root.

```bash
weights=tcm_n128_005_art_antismooth.pth
python scripts/profile_batch.py "$weights" images --limit 8 --repeat 5
python scripts/verify_batch.py "$weights" images
```

The [folder verifier](../../scripts/verify_batch.py) applies service padding and compares both serialized streams, shapes, full reconstructed tensor bytes including padding, and pickled containers. It runs a single tile size at a time to leave room for eager inference on the same GPU. It exits with an error if any comparison fails. This is a fidelity check, separate from the throughput benchmark.

For the [full comparison](prior.csv), the eager reference used the original attention scheduling from commit `dae4513`. All 111 padded tensors and stream pairs matched exactly and all eight serialized files were identical. The current eager path uses the new attention scheduling and also matched the batch path on every [benchmark crop](fusion.csv). These checks cover this GPU, software stack, input set and checkpoint. Repeat the comparison after changing the CUDA or PyTorch stack, especially if the reduction order changes.

In a separate run of the [folder CLI](batch.md#run-on-folders), the same 100.2 MP took **13.880 seconds to encode** and **15.616 seconds to decode**. All eight containers matched the saved FP16 service files and all eight output PNGs matched the previous batch run byte for byte. These timings include loading images, capturing graphs for multiple sizes and writing files after initialization. The benefit on this short folder run was smaller than on the warmed batches.

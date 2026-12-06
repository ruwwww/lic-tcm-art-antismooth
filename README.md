# LIC-TCM Art Anti-Smooth: Perceptual Artwork Compression Benchmark & Decoder Fine-Tuning

**Pretrained Weights on HuggingFace:** [ruwwww/lic-tcm-art-antismooth](https://huggingface.co/ruwwww/lic-tcm-art-antismooth)

An empirical study and prototype for **perceptual artwork hoarding** (anime lineart, painterly digital illustrations, high-res RGBA PNGs up to 44 MP), benchmarking **InterDigital CompressAI** (`cheng2020_attn`, `mbt2018_mean`, `bmshj2018_hyperprior`), **LIC-TCM** (CVPR 2023), and **FTIC** (ICLR 2024) against **JPEG XL**, **AVIF**, **WebP**, and **JPEG 4:4:4**—followed by a **decoder-only (`g_s`) anti-smoothing fine-tuning** of `LIC-TCM (N=128, λ=0.05)` on 17,836 artwork images.

---

## Key Findings

1. **Built-in CompressAI Zoo vs. Classical SoTA (`AVIF` / `JPEG XL`):**
   - `cheng2020_attn` (max `q6`) is bottlenecked by sequential CPU autoregressive entropy coding (`~39s` decode on `<3.5 MP` images) and plateaus around `LPIPS_alex = 0.038`.
   - `mbt2018_mean` and `bmshj2018_hyperprior` suffered **26/64 `NaN` reconstruction failures** on CUDA due to 1-ULP floating-point drift between encoder/decoder `h_s(z_hat)` desynchronizing CompressAI's `rANS` entropy decoder.
   - For visually-lossless archival hoarding (`LPIPS < 0.01`, native alpha/metadata/viewer support, `~15–70 ms` decode), **AVIF (`q80–q90`)** and **JPEG XL (`q90–q95`)** remain the practical SoTA.

2. **Next-Gen Learned Codecs (`LIC-TCM` & `FTIC`):**
   - **LIC-TCM (`N=128, λ=0.05`)** eliminated `cheng2020_attn`'s 39s CPU bottleneck (`0.69s` decode on 900×1350, `+5.5 dB` PSNR at identical `0.41–0.42 BPP`) with **0 NaNs** across all 8 test images (up to 44 MP).
   - **FTIC (`MS-SSIM 60.50`)** preserved crisp anime lineart (`0.311 BPP`, `LPIPS 0.0137`), though its official reference `compress()` contains an unvectorized 4-level Python loop.

3. **Solving MSE Over-Smoothing at Zero Extra Bitrate (`LIC-TCM Art Anti-Smooth`):**
   - MSE-trained neural codecs average out fine brush grain and ink strokes (*Perception–Distortion Tradeoff*).
   - By **freezing `g_a` and all entropy/hyperprior modules** and fine-tuning **only the decoder `g_s`** (`21.1M` / `76.6M` params) for `1,500` steps on `512×512` artwork patches (`17,836` images) with:
     $$\mathcal{L} = 1.0\,\mathcal{L}_{\text{Charbonnier}} + 0.15\,\text{DISTS} + 1.5\,\text{FocalFreqLoss} + 0.25\,\text{SobelEdge}$$
   - We achieved **17%–35% LPIPS reduction** and **39%–50% DISTS reduction** across all 8 held-out images at **0.000 extra BPP** and **100% bitstream compatibility** with standard `tcm_n128_005.pth`.

---

## Results: `LIC-TCM Art Anti-Smooth` vs. Baseline (Full Bitstream `compress()` / `decompress()`)

| Held-Out Image | Size (BPP) | Baseline `LIC-TCM` LPIPS_a | **Art Anti-Smooth** LPIPS_a | LPIPS Δ | Fine-Tuned DISTS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `140463133_p0.png` (RGBA 2K) | 92.7 KB (0.146) | 0.0147 | **0.0095** | **-35.4%** | 0.0206 |
| `danbooru_10112189` (Anime Lineart) | 62.5 KB (0.422) | 0.0173 | **0.0143** | **-17.3%** | **0.0153** *(from 0.0250)* |
| `danbooru_12302624` (1920×1440) | 90.8 KB (0.269) | 0.0176 | **0.0123** | **-30.1%** | 0.0257 |
| `danbooru_2047140` (26.5 MP) | 1088.8 KB (0.336) | 0.1032 | **0.0745** | **-27.8%** | 0.0561 |
| `danbooru_4904897` (44 MP) | 476.1 KB (0.089) | 0.0527 | **0.0363** | **-31.1%** | 0.0551 |
| `danbooru_5028597` (Painterly) | 256.0 KB (0.708) | 0.0358 | **0.0250** | **-30.2%** | **0.0242** *(from 0.0378)* |
| `danbooru_5186745` (1214×2092) | 49.1 KB (0.158) | 0.0405 | **0.0283** | **-30.1%** | 0.0382 |
| `danbooru_9774674` (3000×5000) | 250.4 KB (0.137) | 0.0083 | **0.0062** | **-25.3%** | 0.0218 |

---

## Visuals & Benchmarks

### Rate-Distortion Curves
![Rate-Distortion Curves](assets/rd_perceptual_curves.png)

### Latency vs. Perceptual Quality
![Speed vs Perceptual Quality](assets/speed_vs_perceptual.png)

### 1:1 Native Pixel Crop Comparisons
![Painterly 1:1 Crop](assets/crop_comparison_painterly.png)
![Lineart 1:1 Crop](assets/crop_comparison_lineart.png)

---

## Quickstart

```bash
git clone https://github.com/ruwwww/lic-tcm-art-antismooth.git
cd lic-tcm-art-antismooth
pip install -r requirements.txt

# Clone LIC-TCM backbone
git clone https://github.com/jmliu206/LIC_TCM.git
```

Download `tcm_n128_005_art_antismooth.pth` from [ruwwww/lic-tcm-art-antismooth](https://huggingface.co/ruwwww/lic-tcm-art-antismooth), then run:
- `scripts/eval_tcm_antismooth.py` — full bitstream `compress()` / `decompress()` evaluation
- `scripts/finetune_tcm_art.py` — decoder-only (`g_s`) anti-smoothing fine-tuning on custom artwork folders
- `scripts/bench_codecs.py` — CompressAI vs. JPEG XL / AVIF / WebP / JPEG 4:4:4 benchmark

*(Note: Pad inputs to a multiple of `p=512` for `LIC-TCM`'s `window_size=8` Swin attention, and tile images `>1536 px` at `1024×1024` for 16 GB VRAM.)*

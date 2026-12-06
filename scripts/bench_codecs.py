import io
import os
import sys
import time
import glob
import math
import csv
import numpy as np
from PIL import Image
import pillow_jxl  # noqa
import pillow_avif  # noqa
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
from pytorch_msssim import ms_ssim
import lpips
import compressai.zoo as zoo

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLES_DIR = "/mnt/data/compressai_exp/samples"
OUT_DIR = "/mnt/data/compressai_exp/out"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Using device: {DEVICE}", flush=True)
lpips_alex = lpips.LPIPS(net="alex").to(DEVICE).eval()
lpips_vgg = lpips.LPIPS(net="vgg").to(DEVICE).eval()


def compute_metrics(orig_t: torch.Tensor, rec_t: torch.Tensor):
    """orig_t, rec_t: [1, 3, H, W] in [0, 1] on CPU or GPU."""
    with torch.no_grad():
        o = orig_t.clamp(0, 1)
        r = rec_t.clamp(0, 1)
        mse = F.mse_loss(o, r).item()
        psnr = 10.0 * math.log10(1.0 / mse) if mse > 1e-12 else 100.0

        # MS-SSIM: run on GPU if <= 3000px else CPU or tiled
        _, _, H, W = o.shape
        if max(H, W) <= 3000:
            ms_val = ms_ssim(o.to(DEVICE), r.to(DEVICE), data_range=1.0, size_average=True).item()
        else:
            # Tile 1024x1024 for MS-SSIM
            vals = []
            for y in range(0, H - 511, 1024):
                for x in range(0, W - 511, 1024):
                    ye = min(y + 1024, H)
                    xe = min(x + 1024, W)
                    if ye - y >= 256 and xe - x >= 256:
                        vals.append(
                            ms_ssim(o[:, :, y:ye, x:xe].to(DEVICE), r[:, :, y:ye, x:xe].to(DEVICE),
                                    data_range=1.0, size_average=True).item()
                        )
            ms_val = float(np.mean(vals)) if vals else 0.0

        # LPIPS in [-1, 1], tiled at 1024x1024 to avoid OOM on 44MP images
        o_norm = o * 2.0 - 1.0
        r_norm = r * 2.0 - 1.0
        if max(H, W) <= 1536:
            la = lpips_alex(o_norm.to(DEVICE), r_norm.to(DEVICE)).item()
            lv = lpips_vgg(o_norm.to(DEVICE), r_norm.to(DEVICE)).item()
        else:
            la_list, lv_list, weights = [], [], []
            tile = 1024
            for y in range(0, H, tile):
                for x in range(0, W, tile):
                    ye = min(y + tile, H)
                    xe = min(x + tile, W)
                    if ye - y < 64 or xe - x < 64:
                        continue
                    ot = o_norm[:, :, y:ye, x:xe].to(DEVICE)
                    rt = r_norm[:, :, y:ye, x:xe].to(DEVICE)
                    area = (ye - y) * (xe - x)
                    la_list.append(lpips_alex(ot, rt).item() * area)
                    lv_list.append(lpips_vgg(ot, rt).item() * area)
                    weights.append(area)
            tot = sum(weights)
            la = sum(la_list) / tot
            lv = sum(lv_list) / tot

    return psnr, ms_val, la, lv


def pad_to_64(x):
    _, _, h, w = x.shape
    pad_h = (64 - h % 64) % 64
    pad_w = (64 - w % 64) % 64
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, h, w


def run_compressai_model(model, img_t: torch.Tensor, tile_size=1024):
    """Run actual compress() and decompress() with tiling if image is large."""
    _, _, H, W = img_t.shape
    total_bytes = 0
    rec_full = torch.zeros_like(img_t)

    t_enc = 0.0
    t_dec = 0.0

    use_tiling = max(H, W) > 1536
    step = tile_size if use_tiling else max(H, W)

    with torch.no_grad():
        for y in range(0, H, step):
            for x in range(0, W, step):
                ye = min(y + step, H)
                xe = min(x + step, W)
                patch = img_t[:, :, y:ye, x:xe].to(DEVICE)
                patch_pad, ph, pw = pad_to_64(patch)

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_enc = model.compress(patch_pad)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                # Count actual bitstream bytes
                for s_list in out_enc["strings"]:
                    for s in s_list:
                        total_bytes += len(s)
                # Plus 4 bytes overhead per tile for shape/header
                total_bytes += 8

                t2 = time.perf_counter()
                out_dec = model.decompress(out_enc["strings"], out_enc["shape"])
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()

                rec_patch = out_dec["x_hat"][:, :, :ph, :pw].cpu().clamp(0, 1)
                rec_full[:, :, y:ye, x:xe] = rec_patch
                t_enc += (t1 - t0)
                t_dec += (t3 - t2)

    return rec_full, total_bytes, t_enc, t_dec


def run_pillow_codec(pil_img: Image.Image, fmt: str, **save_kwargs):
    buf = io.BytesIO()
    t0 = time.perf_counter()
    pil_img.save(buf, format=fmt, **save_kwargs)
    t_enc = time.perf_counter() - t0
    size_bytes = buf.tell()

    buf.seek(0)
    t1 = time.perf_counter()
    rec_pil = Image.open(buf).convert("RGB")
    rec_pil.load()
    t_dec = time.perf_counter() - t1

    rec_t = to_tensor(rec_pil).unsqueeze(0)
    return rec_t, rec_pil, size_bytes, t_enc, t_dec


def main():
    image_paths = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*")))
    # Load models
    neural_configs = [
        ("cheng2020_attn", "mse", [3, 5, 6]),
        ("cheng2020_attn", "ms-ssim", [3, 5, 6]),
        ("mbt2018_mean", "mse", [4, 6, 8]),
        ("mbt2018_mean", "ms-ssim", [4, 6, 8]),
        ("bmshj2018_hyperprior", "mse", [5, 7, 8]),
    ]

    classical_configs = [
        ("JXL_lossless", "JXL", {"lossless": True, "effort": 7}),
        ("JXL_q95", "JXL", {"quality": 95, "effort": 7}),
        ("JXL_q90", "JXL", {"quality": 90, "effort": 7}),
        ("JXL_q85", "JXL", {"quality": 85, "effort": 7}),
        ("JXL_q80", "JXL", {"quality": 80, "effort": 7}),
        ("AVIF_q90", "AVIF", {"quality": 90, "speed": 6}),
        ("AVIF_q80", "AVIF", {"quality": 80, "speed": 6}),
        ("AVIF_q70", "AVIF", {"quality": 70, "speed": 6}),
        ("AVIF_q60", "AVIF", {"quality": 60, "speed": 6}),
        ("WEBP_lossless", "WEBP", {"lossless": True, "method": 6}),
        ("WEBP_q95", "WEBP", {"quality": 95, "method": 6}),
        ("WEBP_q90", "WEBP", {"quality": 90, "method": 6}),
        ("WEBP_q85", "WEBP", {"quality": 85, "method": 6}),
        ("JPEG_q95_444", "JPEG", {"quality": 95, "subsampling": 0, "optimize": True}),
        ("JPEG_q90_444", "JPEG", {"quality": 90, "subsampling": 0, "optimize": True}),
    ]

    csv_path = "/mnt/data/compressai_exp/results.csv"
    fieldnames = [
        "image", "orig_ext", "orig_mode", "width", "height", "orig_bytes",
        "codec", "metric_opt", "quality", "comp_bytes", "bpp", "ratio", "saved_pct",
        "psnr", "ms_ssim", "lpips_alex", "lpips_vgg", "enc_s", "dec_s"
    ]
    rows = []

    # 1. Run classical codecs first (fast, no GPU model switching)
    for img_path in image_paths:
        bn = os.path.basename(img_path)
        orig_bytes = os.path.getsize(img_path)
        orig_ext = os.path.splitext(bn)[1].lower()
        raw_pil = Image.open(img_path)
        orig_mode = raw_pil.mode
        pil_rgb = raw_pil.convert("RGB")
        W, H = pil_rgb.size
        orig_t = to_tensor(pil_rgb).unsqueeze(0)
        print(f"\n=== Image: {bn} ({W}x{H}, {orig_mode}, {orig_bytes/1024:.1f} KB) ===", flush=True)

        for cname, fmt, kwargs in classical_configs:
            try:
                rec_t, rec_pil, comp_bytes, t_enc, t_dec = run_pillow_codec(pil_rgb, fmt, **kwargs)
                psnr, ms_val, la, lv = compute_metrics(orig_t, rec_t)
                bpp = comp_bytes * 8.0 / (W * H)
                ratio = orig_bytes / comp_bytes
                saved = (1.0 - comp_bytes / orig_bytes) * 100.0
                print(f"  {cname:16s} | {comp_bytes/1024:8.1f} KB | bpp={bpp:.3f} | saved={saved:5.1f}% | PSNR={psnr:5.2f} | MS-SSIM={ms_val:.4f} | LPIPS_a={la:.4f} | enc={t_enc:.2f}s dec={t_dec:.2f}s", flush=True)
                rows.append({
                    "image": bn, "orig_ext": orig_ext, "orig_mode": orig_mode,
                    "width": W, "height": H, "orig_bytes": orig_bytes,
                    "codec": cname, "metric_opt": "perceptual", "quality": kwargs.get("quality", "lossless"),
                    "comp_bytes": comp_bytes, "bpp": round(bpp, 4), "ratio": round(ratio, 3),
                    "saved_pct": round(saved, 2), "psnr": round(psnr, 3),
                    "ms_ssim": round(ms_val, 5), "lpips_alex": round(la, 5), "lpips_vgg": round(lv, 5),
                    "enc_s": round(t_enc, 3), "dec_s": round(t_dec, 3),
                })
                if bn.startswith("danbooru_5028597") or bn.startswith("danbooru_10112189"):
                    if cname in ("JXL_q90", "JXL_q85", "AVIF_q80", "WEBP_q90"):
                        rec_pil.save(os.path.join(OUT_DIR, f"{bn}__{cname}.png"))
            except Exception as e:
                print(f"  {cname:16s} | ERROR: {e}", flush=True)

    # 2. Run CompressAI neural codecs (load each model once, run across all images)
    for arch, metric_opt, qualities in neural_configs:
        fn = getattr(zoo, arch)
        for q in qualities:
            cname = f"{arch}_{metric_opt}_q{q}"
            try:
                print(f"\n>>> Loading {cname} ...", flush=True)
                model = fn(quality=q, metric=metric_opt, pretrained=True).to(DEVICE).eval()
                model.update(force=True)
            except Exception as e:
                print(f"  SKIP {cname}: {e}", flush=True)
                continue

            for img_path in image_paths:
                bn = os.path.basename(img_path)
                orig_bytes = os.path.getsize(img_path)
                orig_ext = os.path.splitext(bn)[1].lower()
                raw_pil = Image.open(img_path)
                orig_mode = raw_pil.mode
                pil_rgb = raw_pil.convert("RGB")
                W, H = pil_rgb.size
                if arch == "cheng2020_attn" and W * H > 3_500_000:
                    print(f"  {bn[:24]:24s} | SKIPPED (>3.5MP autoregressive CPU bottleneck)", flush=True)
                    continue
                orig_t = to_tensor(pil_rgb).unsqueeze(0)

                try:
                    rec_t, comp_bytes, t_enc, t_dec = run_compressai_model(model, orig_t, tile_size=1024)
                    psnr, ms_val, la, lv = compute_metrics(orig_t, rec_t)
                    bpp = comp_bytes * 8.0 / (W * H)
                    ratio = orig_bytes / comp_bytes
                    saved = (1.0 - comp_bytes / orig_bytes) * 100.0
                    print(f"  {bn[:24]:24s} | {comp_bytes/1024:8.1f} KB | bpp={bpp:.3f} | saved={saved:5.1f}% | PSNR={psnr:5.2f} | MS-SSIM={ms_val:.4f} | LPIPS_a={la:.4f} | enc={t_enc:.2f}s dec={t_dec:.2f}s", flush=True)
                    rows.append({
                        "image": bn, "orig_ext": orig_ext, "orig_mode": orig_mode,
                        "width": W, "height": H, "orig_bytes": orig_bytes,
                        "codec": f"{arch}_{metric_opt}", "metric_opt": metric_opt, "quality": q,
                        "comp_bytes": comp_bytes, "bpp": round(bpp, 4), "ratio": round(ratio, 3),
                        "saved_pct": round(saved, 2), "psnr": round(psnr, 3),
                        "ms_ssim": round(ms_val, 5), "lpips_alex": round(la, 5), "lpips_vgg": round(lv, 5),
                        "enc_s": round(t_enc, 3), "dec_s": round(t_dec, 3),
                    })
                    if bn.startswith("danbooru_5028597") or bn.startswith("danbooru_10112189"):
                        if q in (5, 6, 8):
                            arr = (rec_t[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                            Image.fromarray(arr).save(os.path.join(OUT_DIR, f"{bn}__{cname}.png"))
                except Exception as e:
                    print(f"  {bn[:24]:24s} | ERROR: {e}", flush=True)

            del model
            torch.cuda.empty_cache()

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nDONE! Saved {len(rows)} rows to {csv_path}", flush=True)


if __name__ == "__main__":
    main()

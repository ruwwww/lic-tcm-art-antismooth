"""Snapshot of the optimized service callback, without the Gradio UI."""
import argparse
import hashlib
import math
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import lpips
import torch
import torch.nn.functional as F
from DISTS_pytorch import DISTS
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import TCM

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('checkpoint', type=Path)
parser.add_argument('images', type=Path)
parser.add_argument('--mixed', action='store_true')
args = parser.parse_args()
DEVICE = torch.device("cuda")
MODEL = TCM().to(DEVICE).eval()
MODEL.load_checkpoint(args.checkpoint)
MODEL.update(force=True)
if args.mixed:
    MODEL.enable_mixed_transforms(torch.float16)
LPIPS_FN = lpips.LPIPS(net="alex").to(DEVICE).eval()
DISTS_FN = DISTS().to(DEVICE).eval()


def pad_to_p(x, p=512):
    _, _, h, w = x.shape
    nh = (h + p - 1) // p * p
    nw = (w + p - 1) // p * p
    pl = (nw - w) // 2
    pr = nw - w - pl
    pt = (nh - h) // 2
    pb = nh - h - pt
    return F.pad(x, (pl, pr, pt, pb), mode="replicate"), (pl, pr, pt, pb)


def crop_pad(x, pad):
    left, right, top, bottom = pad
    return x[..., top:x.size(-2) - bottom, left:x.size(-1) - right]


class ImageMetrics:
    """Accumulate quality on decoded tiles before rounding to RGB bytes."""

    def __init__(self, width, height):
        self.pixels = width * height
        self.squared_error = 0.0
        self.lpips = self.dists = 0.0
        self.perceptual_pixels = 0
        self.ssim_scores = []
        # Preserve whole-image MS-SSIM for medium-sized tiled images.
        self.whole = None
        if 1536 < max(width, height) <= 2500 and min(width, height) > 160:
            self.whole = torch.empty((2, 3, height, width), device=DEVICE)

    def add(self, original, decoded, x, y):
        h, w = decoded.shape[-2:]
        area = h * w
        self.squared_error += F.mse_loss(original, decoded).item() * area
        if self.whole is not None:
            self.whole[:1, :, y:y+h, x:x+w] = original
            self.whole[1:, :, y:y+h, x:x+w] = decoded
        elif min(h, w) >= 256 or (area == self.pixels and min(h, w) > 160):
            self.ssim_scores.append(ms_ssim(original, decoded, data_range=1.0).item())

        if min(h, w) < 64:
            return
        self.perceptual_pixels += area
        if LPIPS_FN is not None:
            self.lpips += area * LPIPS_FN(original * 2 - 1, decoded * 2 - 1).item()
        if DISTS_FN is not None:
            self.dists += area * DISTS_FN(original, decoded, require_grad=False, batch_average=True).item()

    def results(self):
        mse = self.squared_error / self.pixels
        psnr = -10.0 * math.log10(mse) if mse > 1e-12 else 100.0
        if self.whole is not None:
            self.ssim_scores.append(ms_ssim(self.whole[:1], self.whole[1:], data_range=1.0).item())
        ms = sum(self.ssim_scores) / len(self.ssim_scores) if self.ssim_scores else None
        count = self.perceptual_pixels
        la = self.lpips / count if count and LPIPS_FN is not None else None
        dv = self.dists / count if count and DISTS_FN is not None else None
        return psnr, ms, la, dv


@torch.inference_mode()
def compress_and_decode(input_path):
    if input_path is None:
        return None, "Please upload an image.", None

    orig_bytes = os.path.getsize(input_path)
    with Image.open(input_path) as source:
        pil_rgb = source.convert("RGB")
    W, H = pil_rgb.size
    step = 1024 if max(H, W) > 1536 else max(H, W)
    rec_pil = Image.new("RGB", pil_rgb.size)
    metrics = ImageMetrics(W, H)
    comp_bytes = 0
    t_enc, t_dec = 0.0, 0.0
    tiles_payload = []

    for y in range(0, H, step):
        for x in range(0, W, step):
            box = (x, y, min(x + step, W), min(y + step, H))
            original = to_tensor(pil_rgb.crop(box)).unsqueeze(0).to(DEVICE)
            pp, padding = pad_to_p(original, 512)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            encoded = MODEL.compress(pp)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            decoded = MODEL.decompress(encoded["strings"], encoded["shape"])
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_enc += t1 - t0
            t_dec += time.perf_counter() - t1

            tile = crop_pad(decoded["x_hat"], padding).contiguous()
            metrics.add(original, tile, x, y)
            rgb = tile[0].permute(1, 2, 0).mul(255).round_().to(torch.uint8)
            rec_pil.paste(Image.fromarray(rgb.contiguous().cpu().numpy()), (x, y))
            comp_bytes += sum(len(s[0]) for s in encoded["strings"]) + 8
            tiles_payload.append((encoded["strings"], encoded["shape"]))
            del pp, original, decoded, tile, rgb

    psnr, ms_val, la, dv = metrics.results()
    ms_str = f"{ms_val:.4f}" if ms_val is not None else "N/A"
    bpp = comp_bytes * 8.0 / (W * H)
    saved = (1.0 - comp_bytes / orig_bytes) * 100.0

    # Save downloadable bitstream
    tmp_bin = os.path.join(output_dir, f"compressed_{os.path.splitext(os.path.basename(input_path))[0]}.tcm")
    with open(tmp_bin, "wb") as bf:
        pickle.dump({"w": W, "h": H, "step": step, "tiles": tiles_payload}, bf)

    lpips_str = f"{la:.4f}" if la is not None else "N/A"
    dists_str = f"{dv:.4f}" if dv is not None else "N/A"
    summary = (
        f"### Compression Results (`{W}×{H}`)\n"
        f"- **Original File:** `{orig_bytes/1024:.1f} KB`\n"
        f"- **Compressed Bitstream:** `{comp_bytes/1024:.1f} KB` (**{saved:.1f}% saved** · `{bpp:.3f} BPP`)\n"
        f"- **PSNR:** `{psnr:.2f} dB` · **MS-SSIM:** `{ms_str}`\n"
        f"- **LPIPS (Alex):** `{lpips_str}` · **DISTS:** `{dists_str}`\n"
        f"- **Latency:** Encode `{t_enc:.2f}s` · Decode `{t_dec:.2f}s` (`{DEVICE}`)"
    )
    return (pil_rgb, rec_pil), summary, tmp_bin


with tempfile.TemporaryDirectory() as output_dir:
    for path in sorted(args.images.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {'.png', '.jpeg', '.jpg', '.webp'}:
            continue
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        (original, rec), summary, name = compress_and_decode(path)
        elapsed = time.perf_counter() - start
        print(path.name, round(elapsed, 4), torch.cuda.max_memory_allocated() // 2**20,
              hashlib.sha256(rec.tobytes()).hexdigest()[:16],
              hashlib.sha256(Path(name).read_bytes()).hexdigest()[:16])
        print(summary)
        del original, rec

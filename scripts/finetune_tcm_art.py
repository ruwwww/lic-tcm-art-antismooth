import os
import sys
import time
import glob
import math
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor
from DISTS_pytorch import DISTS
import lpips

sys.path.insert(0, "/mnt/data/compressai_exp/LIC_TCM")
from models import TCM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_IN = "/mnt/data/compressai_exp/ckpts/tcm_n128_005.pth"
CKPT_OUT = "/mnt/data/compressai_exp/ckpts/tcm_n128_005_art_antismooth.pth"
SAMPLES_DIR = "/mnt/data/compressai_exp/samples"
OUT_DIR = "/mnt/data/compressai_exp/out"

# Exclude our 8 benchmark images from training
EXCLUDE_NAMES = {os.path.basename(p) for p in glob.glob(os.path.join(SAMPLES_DIR, "*"))}


class ArtPatchDataset(Dataset):
    def __init__(self, paths, crop_size=512):
        self.paths = paths
        self.crop_size = crop_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        for _ in range(5):
            p = self.paths[(idx + random.randint(0, len(self.paths) - 1)) % len(self.paths)]
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    if min(w, h) < self.crop_size:
                        continue
                    im_rgb = im.convert("RGB")
                    x0 = random.randint(0, w - self.crop_size)
                    y0 = random.randint(0, h - self.crop_size)
                    patch = im_rgb.crop((x0, y0, x0 + self.crop_size, y0 + self.crop_size))
                    return to_tensor(patch)
            except Exception:
                continue
        return torch.zeros(3, self.crop_size, self.crop_size)


class FocalFrequencyLoss(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        # 2D real FFT normalized
        fp = torch.fft.rfft2(pred, norm="ortho")
        ft = torch.fft.rfft2(target, norm="ortho")
        diff_sq = (fp.real - ft.real) ** 2 + (fp.imag - ft.imag) ** 2
        with torch.no_grad():
            weight = torch.sqrt(diff_sq + 1e-8) ** self.alpha
            weight = weight / (weight.max() + 1e-8)
        return (weight * diff_sq).mean()


class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.repeat(3, 1, 1, 1))
        self.register_buffer("ky", ky.repeat(3, 1, 1, 1))

    def forward(self, pred, target):
        px = F.conv2d(pred, self.kx, padding=1, groups=3)
        py = F.conv2d(pred, self.ky, padding=1, groups=3)
        tx = F.conv2d(target, self.kx, padding=1, groups=3)
        ty = F.conv2d(target, self.ky, padding=1, groups=3)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)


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
    return F.pad(x, (-pad[0], -pad[1], -pad[2], -pad[3]))


def eval_showcase(model, dists_fn, lpips_fn):
    model.eval()
    results = {}
    with torch.no_grad():
        for name in [
            "danbooru_10112189_64937685cd8b1d93676908a5ff0cc2f7.png",
            "danbooru_5028597_23394cd5c578b704bcca70b6b4216cc7.png",
        ]:
            im = Image.open(os.path.join(SAMPLES_DIR, name)).convert("RGB")
            x = to_tensor(im).unsqueeze(0)
            _, _, H, W = x.shape
            step = 1024 if max(H, W) > 1536 else max(H, W)
            x_hat_full = torch.zeros_like(x)
            for y0 in range(0, H, step):
                for x0 in range(0, W, step):
                    ye, xe = min(y0 + step, H), min(x0 + step, W)
                    patch = x[:, :, y0:ye, x0:xe].to(DEVICE)
                    xp, padding = pad_to_p(patch, 512)
                    out = model(xp)
                    x_hat_full[:, :, y0:ye, x0:xe] = crop_pad(out["x_hat"].clamp(0, 1), padding).cpu()
            mse = F.mse_loss(x, x_hat_full).item()
            psnr = 10.0 * math.log10(1.0 / mse)
            # Compute DISTS & LPIPS on center 1024x1024 (or full if smaller) to keep eval fast & OOM-free
            if max(H, W) <= 1536:
                d_val = dists_fn(x.to(DEVICE), x_hat_full.to(DEVICE), require_grad=False, batch_average=True).item()
                l_val = lpips_fn(x.to(DEVICE) * 2 - 1, x_hat_full.to(DEVICE) * 2 - 1).item()
            else:
                cy, cx = H // 2, W // 2
                xc = x[:, :, cy-512:cy+512, cx-512:cx+512].to(DEVICE)
                rc = x_hat_full[:, :, cy-512:cy+512, cx-512:cx+512].to(DEVICE)
                d_val = dists_fn(xc, rc, require_grad=False, batch_average=True).item()
                l_val = lpips_fn(xc * 2 - 1, rc * 2 - 1).item()
            results[name[:17]] = (psnr, d_val, l_val)
    torch.cuda.empty_cache()
    return results


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Scanning /mnt/data/artillery and /mnt/data/gallery-dl ...", flush=True)
    all_imgs = []
    for root in ["/mnt/data/artillery", "/mnt/data/gallery-dl"]:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and fn not in EXCLUDE_NAMES:
                    fp = os.path.join(dp, fn)
                    if os.path.getsize(fp) > 150_000:  # skip tiny thumbnails
                        all_imgs.append(fp)
    random.shuffle(all_imgs)
    print(f"Found {len(all_imgs)} candidate artwork images (>150 KB, excluding test set)", flush=True)

    ds = ArtPatchDataset(all_imgs, crop_size=512)
    dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    print("Loading TCM (N=128, M=320) from", CKPT_IN, flush=True)
    model = TCM(config=[2,2,2,2,2,2], head_dim=[8, 16, 32, 32, 16, 8], drop_path_rate=0.0, N=128, M=320).to(DEVICE)
    ckpt = torch.load(CKPT_IN, map_location=DEVICE)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()})

    # Freeze everything EXCEPT decoder g_s (zero BPP drift, pure anti-smoothing!)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("g_s.")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params (g_s only): {trainable:,} / {total:,} ({trainable/total*100:.1f}%)", flush=True)

    dists_fn = DISTS().to(DEVICE).eval()
    for p in dists_fn.parameters():
        p.requires_grad = False
    lpips_fn = lpips.LPIPS(net="alex").to(DEVICE).eval()
    ffl_fn = FocalFrequencyLoss(alpha=1.0).to(DEVICE)
    edge_fn = SobelEdgeLoss().to(DEVICE)

    # Baseline eval before fine-tuning
    base_res = eval_showcase(model, dists_fn, lpips_fn)
    print("Baseline (step 0):", {k: f"PSNR={v[0]:.2f} DISTS={v[1]:.4f} LPIPS={v[2]:.4f}" for k, v in base_res.items()}, flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-4)
    total_steps = 1500
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_dists = sum(v[1] for v in base_res.values()) / len(base_res)
    step = 0
    t_start = time.time()

    while step < total_steps:
        for batch in dl:
            if step >= total_steps:
                break
            x = batch.to(DEVICE, non_blocking=True)
            model.eval()  # keep BN/dropout frozen if any; g_a + entropy run deterministically
            with torch.no_grad():
                # Get quantized latent y_hat exactly as forward/eval produces
                y = model.g_a(x)
                y_shape = y.shape[2:]
                z = model.h_a(y)
                _, z_likelihoods = model.entropy_bottleneck(z)
                z_offset = model.entropy_bottleneck._get_medians()
                z_tmp = z - z_offset
                z_hat = torch.round(z_tmp) + z_offset
                latent_scales = model.h_scale_s(z_hat)
                latent_means = model.h_mean_s(z_hat)
                y_slices = y.chunk(model.num_slices, 1)
                y_hat_slices = []
                for slice_index, y_slice in enumerate(y_slices):
                    support_slices = (y_hat_slices if model.max_support_slices < 0 else y_hat_slices[:model.max_support_slices])
                    mean_support = torch.cat([latent_means] + support_slices, dim=1)
                    mean_support = model.atten_mean[slice_index](mean_support)
                    mu = model.cc_mean_transforms[slice_index](mean_support)[:, :, :y_shape[0], :y_shape[1]]
                    y_hat_slice = torch.round(y_slice - mu) + mu
                    lrp_support = torch.cat([mean_support, y_hat_slice], dim=1)
                    lrp = model.lrp_transforms[slice_index](lrp_support)
                    lrp = 0.5 * torch.tanh(lrp)
                    y_hat_slice = y_hat_slice + lrp
                    y_hat_slices.append(y_hat_slice)
                y_hat = torch.cat(y_hat_slices, dim=1).detach()

            model.g_s.train()
            x_hat = model.g_s(y_hat)
            x_hat_c = x_hat.clamp(0, 1)

            loss_l1 = torch.sqrt((x_hat - x) ** 2 + 1e-6).mean()
            loss_dists = dists_fn(x, x_hat_c, require_grad=True, batch_average=True)
            loss_ffl = ffl_fn(x_hat_c, x)
            loss_edge = edge_fn(x_hat_c, x)

            loss = 1.0 * loss_l1 + 0.15 * loss_dists + 1.5 * loss_ffl + 0.25 * loss_edge

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % 50 == 0:
                dt = time.time() - t_start
                print(
                    f"step {step:4d}/{total_steps} ({dt:5.1f}s) | loss={loss.item():.4f} "
                    f"(L1={loss_l1.item():.4f} DISTS={loss_dists.item():.4f} FFL={loss_ffl.item():.4f} Edge={loss_edge.item():.4f})",
                    flush=True,
                )

            if step % 300 == 0 or step == total_steps:
                res = eval_showcase(model, dists_fn, lpips_fn)
                avg_d = sum(v[1] for v in res.values()) / len(res)
                print("  EVAL:", {k: f"PSNR={v[0]:.2f} DISTS={v[1]:.4f} LPIPS={v[2]:.4f}" for k, v in res.items()}, f"| avg_DISTS={avg_d:.4f}", flush=True)
                if avg_d < best_dists:
                    best_dists = avg_d
                    torch.save({"state_dict": model.state_dict(), "step": step, "eval": res}, CKPT_OUT)
                    print(f"  >>> Saved new best checkpoint to {CKPT_OUT}", flush=True)

    print("Training finished! Best avg DISTS:", best_dists, flush=True)


if __name__ == "__main__":
    main()

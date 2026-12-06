import os
import sys
import csv
import time
import glob
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
from pytorch_msssim import ms_ssim
from DISTS_pytorch import DISTS
import lpips

sys.path.insert(0, "/mnt/data/compressai_exp/LIC_TCM")
from models import TCM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLES_DIR = "/mnt/data/compressai_exp/samples"
OUT_DIR = "/mnt/data/compressai_exp/out"
CKPT = "/mnt/data/compressai_exp/ckpts/tcm_n128_005_art_antismooth.pth"

lpips_alex = lpips.LPIPS(net="alex").to(DEVICE).eval()
lpips_vgg = lpips.LPIPS(net="vgg").to(DEVICE).eval()
dists_fn = DISTS().to(DEVICE).eval()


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


def compute_metrics(orig_t, rec_t):
    with torch.no_grad():
        o = orig_t.clamp(0, 1)
        r = rec_t.clamp(0, 1)
        mse = F.mse_loss(o, r).item()
        psnr = 10.0 * math.log10(1.0 / mse) if mse > 1e-12 else 100.0
        _, _, H, W = o.shape
        if max(H, W) <= 2500:
            ms_val = ms_ssim(o.to(DEVICE), r.to(DEVICE), data_range=1.0, size_average=True).item()
        else:
            vals = []
            for y in range(0, H - 255, 1024):
                for x in range(0, W - 255, 1024):
                    ye, xe = min(y + 1024, H), min(x + 1024, W)
                    vals.append(ms_ssim(o[:, :, y:ye, x:xe].to(DEVICE), r[:, :, y:ye, x:xe].to(DEVICE), data_range=1.0, size_average=True).item())
            ms_val = float(np.mean(vals))

        o_n, r_n = o * 2 - 1, r * 2 - 1
        if max(H, W) <= 1536:
            la = lpips_alex(o_n.to(DEVICE), r_n.to(DEVICE)).item()
            lv = lpips_vgg(o_n.to(DEVICE), r_n.to(DEVICE)).item()
            dv = dists_fn(o.to(DEVICE), r.to(DEVICE), require_grad=False, batch_average=True).item()
        else:
            la_l, lv_l, dv_l, w_l = [], [], [], []
            for y in range(0, H, 1024):
                for x in range(0, W, 1024):
                    ye, xe = min(y + 1024, H), min(x + 1024, W)
                    if ye - y < 64 or xe - x < 64:
                        continue
                    area = (ye - y) * (xe - x)
                    ot, rt = o[:, :, y:ye, x:xe].to(DEVICE), r[:, :, y:ye, x:xe].to(DEVICE)
                    la_l.append(lpips_alex(ot * 2 - 1, rt * 2 - 1).item() * area)
                    lv_l.append(lpips_vgg(ot * 2 - 1, rt * 2 - 1).item() * area)
                    dv_l.append(dists_fn(ot, rt, require_grad=False, batch_average=True).item() * area)
                    w_l.append(area)
            tot = sum(w_l)
            la, lv, dv = sum(la_l) / tot, sum(lv_l) / tot, sum(dv_l) / tot
    return psnr, ms_val, la, lv, dv


def main():
    model = TCM(config=[2,2,2,2,2,2], head_dim=[8, 16, 32, 32, 16, 8], drop_path_rate=0.0, N=128, M=320).to(DEVICE).eval()
    ckpt = torch.load(CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.update(force=True)

    rows = []
    for img_path in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*"))):
        bn = os.path.basename(img_path)
        orig_bytes = os.path.getsize(img_path)
        pil_rgb = Image.open(img_path).convert("RGB")
        W, H = pil_rgb.size
        orig_t = to_tensor(pil_rgb).unsqueeze(0)
        step = 1024 if max(H, W) > 1536 else max(H, W)
        rec_full = torch.zeros_like(orig_t)
        comp_bytes = 0
        t_enc, t_dec = 0.0, 0.0

        with torch.no_grad():
            for y in range(0, H, step):
                for x in range(0, W, step):
                    ye, xe = min(y + step, H), min(x + step, W)
                    pp, padding = pad_to_p(orig_t[:, :, y:ye, x:xe].to(DEVICE), 512)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out_enc = model.compress(pp)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    t2 = time.perf_counter()
                    out_dec = model.decompress(out_enc["strings"], out_enc["shape"])
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    rec_full[:, :, y:ye, x:xe] = crop_pad(out_dec["x_hat"], padding).cpu().clamp(0, 1)
                    comp_bytes += sum(len(s[0]) for s in out_enc["strings"]) + 8
                    t_enc += (t1 - t0)
                    t_dec += (t3 - t2)

        psnr, ms_val, la, lv, dv = compute_metrics(orig_t, rec_full)
        bpp = comp_bytes * 8.0 / (W * H)
        saved = (1.0 - comp_bytes / orig_bytes) * 100.0
        print(f"  {bn[:24]:24s} | {comp_bytes/1024:8.1f} KB | bpp={bpp:.3f} | saved={saved:5.1f}% | PSNR={psnr:5.2f} | MS-SSIM={ms_val:.4f} | LPIPS_a={la:.4f} | DISTS={dv:.4f} | dec={t_dec:.2f}s", flush=True)
        rows.append({
            "image": bn, "codec": "LIC_TCM_Art_AntiSmooth", "quality": "0.05_ft",
            "orig_bytes": orig_bytes, "comp_bytes": comp_bytes, "bpp": round(bpp, 4),
            "saved_pct": round(saved, 2), "psnr": round(psnr, 3), "ms_ssim": round(ms_val, 5),
            "lpips_alex": round(la, 5), "lpips_vgg": round(lv, 5), "dists": round(dv, 5),
            "enc_s": round(t_enc, 3), "dec_s": round(t_dec, 3),
        })
        if bn.startswith("danbooru_5028597") or bn.startswith("danbooru_10112189"):
            arr = (rec_full[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(OUT_DIR, f"{bn}__LIC_TCM_Art_AntiSmooth.png"))

    with open("/mnt/data/compressai_exp/tcm_antismooth_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()

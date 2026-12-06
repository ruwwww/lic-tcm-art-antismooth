import os
import sys
import io
import time
import math
import pickle
import tempfile
import subprocess
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
from pytorch_msssim import ms_ssim
import gradio as gr

try:
    from DISTS_pytorch import DISTS
    HAS_DISTS = True
except ImportError:
    HAS_DISTS = False

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

# Locate LIC_TCM repo
TCM_REPO_CANDIDATES = [
    "/mnt/data/compressai_exp/LIC_TCM",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "LIC_TCM"),
]
TCM_REPO = next((p for p in TCM_REPO_CANDIDATES if os.path.isdir(p)), None)
if TCM_REPO is None:
    TCM_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LIC_TCM")
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/jmliu206/LIC_TCM.git", TCM_REPO])

sys.path.insert(0, TCM_REPO)
from models import TCM  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Locate or download fine-tuned checkpoint
CKPT_CANDIDATES = [
    "/mnt/data/compressai_exp/ckpts/tcm_n128_005_art_antismooth.pth",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "tcm_n128_005_art_antismooth.pth"),
]
CKPT_PATH = next((p for p in CKPT_CANDIDATES if os.path.isfile(p)), None)
if CKPT_PATH is None:
    from huggingface_hub import hf_hub_download
    CKPT_PATH = hf_hub_download(
        repo_id="ruwwww/lic-tcm-art-antismooth",
        filename="tcm_n128_005_art_antismooth.pth",
    )

print(f"Loading LIC-TCM Art Anti-Smooth from {CKPT_PATH} on {DEVICE} ...", flush=True)
MODEL = TCM(config=[2, 2, 2, 2, 2, 2], head_dim=[8, 16, 32, 32, 16, 8], drop_path_rate=0.0, N=128, M=320).to(DEVICE).eval()
ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
MODEL.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
MODEL.update(force=True)

LPIPS_FN = lpips.LPIPS(net="alex").to(DEVICE).eval() if HAS_LPIPS else None
DISTS_FN = DISTS().to(DEVICE).eval() if HAS_DISTS else None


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
            ms_val = float(np.mean(vals)) if vals else 0.0

        la, dv = None, None
        if LPIPS_FN is not None or DISTS_FN is not None:
            if max(H, W) <= 1536:
                ot, rt = o.to(DEVICE), r.to(DEVICE)
                if LPIPS_FN is not None:
                    la = LPIPS_FN(ot * 2 - 1, rt * 2 - 1).item()
                if DISTS_FN is not None:
                    dv = DISTS_FN(ot, rt, require_grad=False, batch_average=True).item()
            else:
                la_l, dv_l, w_l = [], [], []
                for y in range(0, H, 1024):
                    for x in range(0, W, 1024):
                        ye, xe = min(y + 1024, H), min(x + 1024, W)
                        if ye - y < 64 or xe - x < 64:
                            continue
                        area = (ye - y) * (xe - x)
                        ot, rt = o[:, :, y:ye, x:xe].to(DEVICE), r[:, :, y:ye, x:xe].to(DEVICE)
                        if LPIPS_FN is not None:
                            la_l.append(LPIPS_FN(ot * 2 - 1, rt * 2 - 1).item() * area)
                        if DISTS_FN is not None:
                            dv_l.append(DISTS_FN(ot, rt, require_grad=False, batch_average=True).item() * area)
                        w_l.append(area)
                tot = sum(w_l)
                if LPIPS_FN is not None:
                    la = sum(la_l) / tot
                if DISTS_FN is not None:
                    dv = sum(dv_l) / tot
    return psnr, ms_val, la, dv


def compress_and_decode(input_path):
    if input_path is None:
        return None, "Please upload an image.", None

    orig_bytes = os.path.getsize(input_path)
    pil_rgb = Image.open(input_path).convert("RGB")
    W, H = pil_rgb.size
    orig_t = to_tensor(pil_rgb).unsqueeze(0)

    step = 1024 if max(H, W) > 1536 else max(H, W)
    rec_full = torch.zeros_like(orig_t)
    comp_bytes = 0
    t_enc, t_dec = 0.0, 0.0
    tiles_payload = []

    with torch.no_grad():
        for y in range(0, H, step):
            for x in range(0, W, step):
                ye, xe = min(y + step, H), min(x + step, W)
                pp, padding = pad_to_p(orig_t[:, :, y:ye, x:xe].to(DEVICE), 512)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_enc = MODEL.compress(pp)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                t2 = time.perf_counter()
                out_dec = MODEL.decompress(out_enc["strings"], out_enc["shape"])
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()

                rec_full[:, :, y:ye, x:xe] = crop_pad(out_dec["x_hat"], padding).cpu().clamp(0, 1)
                comp_bytes += sum(len(s[0]) for s in out_enc["strings"]) + 8
                tiles_payload.append((out_enc["strings"], out_enc["shape"]))
                t_enc += (t1 - t0)
                t_dec += (t3 - t2)

    rec_pil = Image.fromarray((rec_full[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
    psnr, ms_val, la, dv = compute_metrics(orig_t, rec_full)
    bpp = comp_bytes * 8.0 / (W * H)
    saved = (1.0 - comp_bytes / orig_bytes) * 100.0

    # Save downloadable bitstream
    tmp_bin = os.path.join(tempfile.gettempdir(), f"compressed_{os.path.splitext(os.path.basename(input_path))[0]}.tcm")
    with open(tmp_bin, "wb") as bf:
        pickle.dump({"w": W, "h": H, "step": step, "tiles": tiles_payload}, bf)

    lpips_str = f"{la:.4f}" if la is not None else "N/A"
    dists_str = f"{dv:.4f}" if dv is not None else "N/A"
    summary = (
        f"### Compression Results (`{W}×{H}`)\n"
        f"- **Original File:** `{orig_bytes/1024:.1f} KB`\n"
        f"- **Compressed Bitstream:** `{comp_bytes/1024:.1f} KB` (**{saved:.1f}% saved** · `{bpp:.3f} BPP`)\n"
        f"- **PSNR:** `{psnr:.2f} dB` · **MS-SSIM:** `{ms_val:.4f}`\n"
        f"- **LPIPS (Alex):** `{lpips_str}` · **DISTS:** `{dists_str}`\n"
        f"- **Latency:** Encode `{t_enc:.2f}s` · Decode `{t_dec:.2f}s` (`{DEVICE}`)"
    )
    return (pil_rgb, rec_pil), summary, tmp_bin


with gr.Blocks(title="LIC-TCM Art Anti-Smooth Live Demo") as demo:
    gr.Markdown(
        "# LIC-TCM Art Anti-Smooth — Live Compression Demo\n"
        "Fine-tuned `LIC-TCM (N=128, λ=0.05)` decoder (`g_s` only) on 17,836 anime & painterly artworks with "
        "`Charbonnier L1 + DISTS + Focal Frequency + Sobel Edge` loss. "
        "Upload any artwork to run full bitstream `compress()` → `decompress()` and inspect the **Original vs. Reconstructed** slider."
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Upload Artwork (PNG / JPG / WebP)")
            btn = gr.Button("Compress & Decode", variant="primary")
            metrics_md = gr.Markdown("Upload an image and click **Compress & Decode**.")
            dl_bin = gr.File(label="Download .tcm Bitstream")
        with gr.Column(scale=2):
            slider = gr.ImageSlider(label="Original (Left) vs. Fine-Tuned LIC-TCM Art Anti-Smooth (Right)", type="pil")

    btn.click(fn=compress_and_decode, inputs=[inp], outputs=[slider, metrics_md, dl_bin])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

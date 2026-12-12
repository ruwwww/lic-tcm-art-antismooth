"""Isolated Comfy Kitchen INT8 ConvRot experiment with real LIC-TCM inputs."""
import argparse
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from comfy_kitchen.backends.cuda import int8_linear, quantize_int8_convrot_weight
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM
from models.batch import TileCodec
from models.tcm import ConvTransBlock


class ConvRot(nn.Module):
    """W8A8, per-output-channel weight scales and dynamic activation scales."""

    def __init__(self, layer):
        super().__init__()
        self.convolution = isinstance(layer, nn.Conv2d)
        weight = layer.weight.half()
        if self.convolution:
            if layer.stride != (1, 1) or layer.groups != 1:
                raise ValueError("Expected a dense stride-1 convolution")
            self.kernel = layer.kernel_size[0]
            weight = weight.permute(0, 2, 3, 1).flatten(1)
        self.q, self.scale = quantize_int8_convrot_weight(weight.contiguous(), 256)
        self.bias = layer.bias.half()

    def forward(self, x):
        if self.convolution:
            if self.kernel == 3:
                # Extract each 3x3 patch in the same (kH, kW, C) order as the weights.
                patches = F.pad(x, (1, 1, 1, 1)).unfold(2, 3, 1).unfold(3, 3, 1)
                x = patches.permute(0, 2, 3, 4, 5, 1).flatten(3)
            else:
                x = x.permute(0, 2, 3, 1)
        y = int8_linear(x.half(), self.q, self.scale, self.bias, torch.float16,
                        convrot=True, convrot_groupsize=256)
        return y.permute(0, 3, 1, 2) if self.convolution else y


def elapsed(layer, x):
    for _ in range(3):
        layer(x)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
    events[0].record()
    for event in events[1:]:
        out = layer(x)
        event.record()
    events[-1].synchronize()
    return out, median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def layers(model, x):
    targets = {"3x3": model.g_a[0].conv2, "1x1": model.g_a[1].conv1_1,
               "mlp": model.g_a[1].trans_block.mlp[2]}
    inputs = {}

    def save(layer, args):
        inputs[layer] = args[0].clone()

    hooks = [layer.register_forward_pre_hook(save) for layer in targets.values()]
    model.image_transform(model.g_a, x)
    for hook in hooks:
        hook.remove()
    for name, layer in targets.items():
        inp = inputs[layer]
        quant = ConvRot(layer)
        with torch.autocast("cuda", dtype=torch.float16):
            ref, fp_ms = elapsed(layer, inp)
            out, int_ms = elapsed(quant, inp)
        error = (ref.float() - out.float()).abs()
        print(name, "shape", tuple(inp.shape), "fp16_ms", fp_ms, "int8_ms", int_ms,
              "mean_absolute_error", error.mean().item(), "max", error.max().item(), flush=True)


def apply_rotation(model, mode):
    for seq in (model.g_a, model.g_s):
        for block in seq:
            if isinstance(block, ConvTransBlock):
                if mode in ("pointwise", "both"):
                    block.conv1_1 = ConvRot(block.conv1_1)
                if mode in ("mlp", "both"):
                    mlp = block.trans_block.mlp
                    mlp[2] = ConvRot(mlp[2])


def measure(model, tiles, repeat):
    session = TileCodec(model)
    times = []
    for _ in range(repeat + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        items = list(session.compress_many(tiles))
        torch.cuda.synchronize()
        middle = time.perf_counter()
        images = list(session.decompress_many(items))
        torch.cuda.synchronize()
        end = time.perf_counter()
        times.append(((middle-start)*1000/len(tiles), (end-middle)*1000/len(tiles)))
    return items, images, [median(values) for values in zip(*times[1:])]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("images", type=Path)
    parser.add_argument("--mode", choices=("layers", "pointwise", "mlp", "both"), default="layers")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TCM().cuda().eval()
    model.load_checkpoint(args.checkpoint)
    model.update(force=True)
    model.enable_mixed_transforms(torch.float16)
    tiles = []
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(path) as im:
                tiles.append(to_tensor(im.convert("RGB").crop((0, 0, 1024, 1024))).unsqueeze(0).cuda())
            if len(tiles) == 8:
                break
    if not tiles:
        parser.error("No supported images")
    if args.mode == "layers":
        layers(model, tiles[0])
        return
    ref, baseline, fp_time = measure(model, tiles, args.repeat)
    print("fp16", *fp_time, flush=True)
    apply_rotation(model, args.mode)
    streams, recon, int_time = measure(model, tiles, args.repeat)
    print(args.mode, *int_time, flush=True)
    for i, (original, a, b) in enumerate(zip(tiles, baseline, recon)):
        def metrics(item, output):
            size = sum(len(s[0]) for s in item["strings"])
            psnr = -10 * torch.log10(F.mse_loss(original, output))
            return size, round(psnr.item(), 5)
        changes = ((a*255).round() != (b*255).round()).any(dim=1).float().mean().item()
        print(i, "same_stream", ref[i] == streams[i], "same_tensor", torch.equal(a, b),
              "rgb_changed_fraction", changes, "original_bytes_psnr", *metrics(ref[i], a),
              "int8_bytes_psnr", *metrics(streams[i], b))


if __name__ == "__main__":
    main()

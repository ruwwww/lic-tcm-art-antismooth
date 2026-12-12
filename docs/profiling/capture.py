"""Single GPU LIC-TCM profiler. Run from the repository root (see README)."""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.cuda import nvtx
from torchvision.transforms.functional import to_tensor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('task', choices=['codec', 'train', 'decoder'])
parser.add_argument('image', type=Path)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--mixed', action='store_true')
parser.add_argument('--no-triton', action='store_true')
parser.add_argument('--no-numba', action='store_true')
parser.add_argument('--cpu-ans', action='store_true', help='Time only compiled rANS calls on CPU arrays')
parser.add_argument('--steps', type=int, default=1)
parser.add_argument('--warmup', type=int, default=3)
parser.add_argument('--trace', action='store_true', help='Add NVTX ranges and CUDA capture boundaries')
args = parser.parse_args()
if args.task != 'train' and not args.checkpoint:
    parser.error('codec and decoder require --checkpoint')

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from models import TCM, tcm

torch.set_num_threads(4)
torch.manual_seed(42)
if args.no_triton:
    tcm.fused_attention = None
if args.no_numba:
    tcm.array_ans = None
model = TCM().cuda().eval()
if args.checkpoint:
    model.load_checkpoint(args.checkpoint)
if args.mixed:
    model.enable_mixed_transforms(torch.float16 if args.task == 'codec' else torch.bfloat16)
size = dict(codec=1024, decoder=512, train=256)[args.task]
with Image.open(args.image) as im:
    rgb = im.convert('RGB')
    x = to_tensor(rgb.crop((0, 0, size, size))).unsqueeze(0)
sync = torch.cuda.synchronize


@torch.inference_mode()
def codec():
    with nvtx.range('encode'):
        enc = model.compress(x)
        sync()
    split = time.perf_counter()
    with nvtx.range('decode'):
        model.decompress(**enc)
        sync()
    return split


def train():
    with nvtx.range('train'):
        trainer.train_one_epoch(model, criterion, data, opt, aux, 0, 1.0)
        sync()


def decoder():
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(), nvtx.range('frozen'):
        model.eval()
        y = model.image_transform(model.g_a, x)
        z = model.h_a(y)
        offset = model.entropy_bottleneck._get_medians()
        means = model.h_mean_s((z - offset).round() + offset)
        slices = []
        for i, part in enumerate(y.chunk(model.num_slices, 1)):
            context = model.atten_mean[i](torch.cat([means, *slices], 1))
            mu = model.cc_mean_transforms[i](context)
            quant = (part - mu).round() + mu
            residual = model.lrp_transforms[i](torch.cat([context, quant], 1))
            slices.append(quant + 0.5 * residual.tanh())
        latent = torch.cat(slices, 1)
    with nvtx.range('synthesis'):
        model.g_s.train()
        out = model.image_transform(model.g_s, latent)
    with nvtx.range('loss'):
        recon = out.clamp(0, 1)
        loss = ((out - x).square() + 1e-6).sqrt().mean()
        loss = loss + 0.15 * dists(x, recon, require_grad=True, batch_average=True)
        loss = loss + 1.5 * freq(recon, x) + 0.25 * edge(recon, x)
    with nvtx.range('backward'):
        loss.backward()
    with nvtx.range('update'):
        torch.nn.utils.clip_grad_norm_(model.g_s.parameters(), 1.0)
        opt.step()
        sync()


if args.task == 'codec':
    x = x.cuda()
    model.update(force=True)
    step = codec
elif args.task == 'train':
    import train as trainer
    data = torch.utils.data.DataLoader(x.pin_memory(), batch_size=1)
    opt, aux = trainer.configure_optimizers(model, SimpleNamespace(learning_rate=1e-4, aux_learning_rate=1e-3))
    criterion = trainer.RateDistortionLoss(0.05)
    step = train
else:
    sys.path.insert(0, str(root / "scripts"))
    from finetune_tcm_art import DISTS, FocalFrequencyLoss, SobelEdgeLoss
    x = x.cuda()
    model.requires_grad_(False)
    model.g_s.requires_grad_(True)
    dists = DISTS().cuda().eval().requires_grad_(False)
    freq, edge = FocalFrequencyLoss().cuda(), SobelEdgeLoss().cuda()
    opt = torch.optim.AdamW(model.g_s.parameters(), lr=5e-5, weight_decay=1e-4, fused=True)
    step = decoder

for _ in range(args.warmup):
    step()
sync()
torch.cuda.reset_peak_memory_stats()
if args.cpu_ans:
    if args.task != 'codec' or tcm.array_ans is None:
        parser.error('--cpu-ans requires codec with Numba')
    cpu_calls = []

    def measure_cpu(fn):
        def timed(*inputs):
            before = time.perf_counter_ns()
            result = fn(*inputs)
            cpu_calls.append((fn.__name__, time.perf_counter_ns() - before))
            return result
        return timed

    tcm.array_ans._encode = measure_cpu(tcm.array_ans._encode)
    tcm.array_ans._decode = measure_cpu(tcm.array_ans._decode)

if args.trace:
    def push_range(module, inputs, name):
        nvtx.range_push(name)

    def pop_range(module, inputs, output):
        nvtx.range_pop()

    for name, module in model.named_modules():
        if name and (name.count('.') <= 1 or isinstance(module, (torch.nn.Conv2d, tcm.WMSA))):
            module.register_forward_pre_hook(lambda m, inputs, n=name: push_range(m, inputs, n))
            module.register_forward_hook(pop_range)
    torch.cuda.cudart().cudaProfilerStart()
for i in range(args.steps):
    start = time.perf_counter()
    middle = step()
    end = time.perf_counter()
    if args.cpu_ans:
        print('cpu_ans_ns', i, *(duration for name, duration in cpu_calls))
        cpu_calls.clear()
    print('sample', i, round((end-start)*1000, 3), torch.cuda.max_memory_allocated() // 2**20,
          *([] if middle is None else [round((middle-start)*1000, 3), round((end-middle)*1000, 3)]))
if args.trace:
    torch.cuda.cudart().cudaProfilerStop()

"""Benchmark one CUDA launch for bit-compatible serial rANS across independent streams."""
import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM, array_ans
from models.batch import TileCodec

encode = cp.RawKernel(r"""
extern "C" __global__ void rans(
    const int *symbols, const int *indexes, const int *cdf,
    const int *lengths, const int *offsets, const unsigned long long *mult,
    const unsigned char *shift, unsigned *out, int *begin, int width, int size) {
    // One block per bitstream. Parallelize the CDF lookups while one lane
    // advances that stream's ordered 64-bit state.
    constexpr int B = 256;
    struct Entry { unsigned long long mult, escape; unsigned start, freq, shift; };
    __shared__ Entry entries[B];
    const int tile = blockIdx.x, lane = threadIdx.x;
    int pos = (tile+1) * (size*2+2);
    unsigned long long state = 1ULL << 31;
    for (int top = size; top > 0; top -= B) {
        const int i = tile*size + top - 1 - lane;
        if (lane < top) {
            int row = indexes[i], end = lengths[row] - 2;
            long long value = (long long)symbols[i] - offsets[row];
            unsigned long long escape = 0;
            if (value < 0 || value >= end) {
                escape = 1 + (value < 0 ? -2*value-1 : 2*(value-end));
                value = end;
            }
            int start = cdf[row*width + value];
            int freq = cdf[row*width + value + 1] - start;
            entries[lane] = {mult[freq], escape, (unsigned)start, (unsigned)freq, shift[freq]};
        }
        __syncthreads();
        if (lane == 0) {
            #pragma unroll 4
            for (int k = 0; k < B && k < top; ++k) {
                Entry e = entries[k];
                if (e.escape) {
                    unsigned long long raw = e.escape - 1;
                    const int digits = (67 - __clzll(raw)) / 4;
                    for (int j = digits - 1; j >= -1; --j) {
                        unsigned v = j < 0 ? digits : ((raw >> (4*j)) & 15);
                        if (state >= (1ULL << 59)) {
                            out[--pos] = state;
                            state >>= 32;
                        }
                        state = (state << 4) | v;
                    }
                }
                if (state >= ((unsigned long long)e.freq << 47)) {
                    out[--pos] = state;
                    state >>= 32;
                }
                unsigned long long q = e.freq == 1 ? state : __umul64hi(state, e.mult) >> e.shift;
                state += q*(65536 - e.freq) + e.start;
            }
        }
        __syncthreads();
    }
    if (lane != 0) return;
    out[pos-2] = state;
    out[pos-1] = state >> 32;
    begin[tile] = pos-2 - tile*(size*2+2);
}
""", "rans")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('images', type=Path)
    parser.add_argument("--limit", type=int, default=8, choices=(8, 32, 64))
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TCM().cuda().eval()
    model.load_checkpoint(args.checkpoint)
    model.update(force=True)
    model.enable_mixed_transforms(torch.float16)
    codec = TileCodec(model)
    rows = []
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(path) as im:
                rgb = im.convert('RGB')
                for y in range(0, im.height, 1024):
                    for x in range(0, im.width, 1024):
                        patch = rgb.crop((x, y, x + 1024, y + 1024))
                        codec.input = to_tensor(patch).unsqueeze(0).cuda()
                        rows.append(codec._analysis()[:2])
                        if args.limit == 8 or len(rows) == args.limit:
                            break
                    if args.limit == 8 or len(rows) == args.limit:
                        break
            if len(rows) == args.limit:
                break
    if not rows:
        parser.error("Expected at least one image")
    symbols, indexes = (torch.stack(tensors) for tensors in zip(*rows))
    tables = codec.y_tables
    recip = array_ans.reciprocal_tables()
    host = [(s.cpu().numpy(), i.cpu().numpy()) for s, i in rows]
    reference = [array_ans._encode(s, i, *tables).tobytes() for s, i in host]
    arrays = [cp.asarray(t) for t in (symbols, indexes, *tables, *recip)]
    n = symbols.shape[1]
    output = cp.empty((len(rows), 2*n+2), dtype=cp.uint32)
    start = cp.empty(len(rows), dtype=cp.int32)
    params = (*arrays, output, start, np.int32(tables[0].shape[1]), np.int32(n))
    for count in sorted({1, min(8, len(rows)), min(32, len(rows)), len(rows)}):
        cpu, gpu, wall = [], [], []
        for _ in range(6):
            tic = perf_counter()
            streams = [array_ans._encode(s, i, *tables, recip).tobytes() for s, i in host[:count]]
            cpu.append(1000*(perf_counter()-tic)/count)
            a, b = cp.cuda.Event(), cp.cuda.Event()
            start_time = perf_counter()
            a.record()
            encode((count,), (256,), params)
            b.record()
            b.synchronize()
            gpu.append(cp.cuda.get_elapsed_time(a, b)/count)
            pos = start[:count].get()
            result = [output[i, pos[i]:].get().tobytes() for i in range(count)]
            wall.append((perf_counter() - start_time)*1000/count)
        matches = sum(reference[i] == result[i] == streams[i]
                      for i in range(count))
        print(count, "streams", matches, "equal", "ms/stream", median(cpu[1:]), "cpu",
              median(gpu[1:]), "gpu", median(wall[1:]), "gpu_with_copy", flush=True)


if __name__ == "__main__":
    main()

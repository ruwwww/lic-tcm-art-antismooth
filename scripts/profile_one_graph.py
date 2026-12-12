"""Compare a complete FP16 round trip in one graph launch to separate replays.

Experimental Linux/CUDA 13 benchmark. CPU callbacks use NumPy buffers only.
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path
from statistics import median

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import TCM, array_ans
from models.batch import TileCodec


class RoundTrip:
    def __init__(self, codec, sample):
        self.codec = codec
        self.runtime = ctypes.CDLL("libcudart.so.13")
        self.callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self._code)
        self.launch = self.runtime.cudaLaunchHostFunc
        self.launch.argtypes = (ctypes.c_void_p, type(self.callback), ctypes.c_void_p)
        self.launch.restype = ctypes.c_int
        self.recip = array_ans.reciprocal_tables()
        self.lookup = array_ans.inverse_cdf(codec.y_tables)
        self.zidx = codec.z_indexes.flatten().numpy()
        model = codec.model
        codec.input = sample.clone()
        n = model.M * (sample.shape[2] // 16) * (sample.shape[3] // 16)
        chunk = n // model.num_slices
        self.host = [torch.empty(size, dtype=torch.int32, pin_memory=True)
                     for size in (n, n, len(self.zidx), chunk, chunk)]
        self.sy, self.iy, self.sz, self.idx, self.part = [buf.numpy() for buf in self.host]
        self.failure = None
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._forward(False)
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.out = self._forward(True)

    def _code(self, stage):
        # Called on a CUDA-managed host thread. Never call CUDA here.
        if self.failure is not None:
            return
        try:
            c = self.codec
            if not stage:
                self.words = array_ans._encode(self.sy, self.iy, *c.y_tables, self.recip)
                self.side = array_ans._encode(self.sz, self.zidx, *c.z_tables)
                symbols, _, _ = array_ans._decode(self.side, 2, self._state(self.side),
                                                  self.zidx, *c.z_tables)
                self.sz[:] = symbols
                self.pos, self.state = 2, self._state(self.words)
            else:
                values, self.pos, self.state = array_ans._decode(
                    self.words, self.pos, self.state, self.idx, *c.y_tables, self.lookup)
                self.part[:] = values
        except Exception as exc:
            self.failure = exc

    @staticmethod
    def _state(words):
        return int(words[0]) + (int(words[1]) << 32)

    def _dispatch(self, stage, capture):
        if capture:
            status = self.launch(self.stream.cuda_stream, self.callback, stage)
            if status:
                raise RuntimeError(f"cudaLaunchHostFunc failed with {status}")
        else:
            self.stream.synchronize()
            self._code(stage)
            if self.failure:
                raise self.failure

    def _forward(self, capture):
        c = self.codec
        m = c.model
        sy, iy, sz = c._analysis()
        for buf, src in zip(self.host, (sy, iy, sz)):
            buf.copy_(src.flatten(), non_blocking=True)
        self._dispatch(0, capture)
        z_hat = self.host[2].cuda(non_blocking=True).view_as(sz) + m.entropy_bottleneck._get_medians()
        scales, means = m.h_scale_s(z_hat), m.h_mean_s(z_hat)
        parts = []
        for i in range(m.num_slices):
            ctx, mu, idx = m._predict_slice(i, parts, means, scales, means.shape[2:])
            self.host[3].copy_(idx.flatten(), non_blocking=True)
            self._dispatch(i + 1, capture)
            symbols = self.host[4].cuda(non_blocking=True).view_as(mu)
            part = m.gaussian_conditional.dequantize(symbols, mu)
            parts.append(m._refine_slice(i, ctx, part))
        return m.image_transform(c.decoder, torch.cat(parts, 1)).clamp_(0, 1)

    def run(self, tile):
        with torch.cuda.stream(self.stream):
            self.codec.input.copy_(tile)
            self.graph.replay()
            self.stream.synchronize()
        if self.failure:
            raise self.failure
        return self.words.tobytes(), self.side.tobytes(), self.out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('images', type=Path)
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    m = TCM().cuda().eval()
    m.load_checkpoint(args.checkpoint)
    m.update(force=True)
    m.enable_mixed_transforms(torch.float16)
    tiles = []
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(path) as im:
                tiles.append(to_tensor(im.convert("RGB").crop((0, 0, 1024, 1024))).unsqueeze(0).cuda())
            if len(tiles) == 8:
                break
    if not tiles:
        parser.error("Expected at least one image")
    codec = TileCodec(m)

    def split(tile):
        enc, = codec.compress_many([tile])
        dec, = codec.decompress_many([enc])
        torch.cuda.synchronize()
        return enc['strings'][0][0], enc['strings'][1][0], dec

    split(tiles[0])
    graph = RoundTrip(TileCodec(m), tiles[0])
    graph.run(tiles[0])
    if args.trace:
        torch.cuda.cudart().cudaProfilerStart()
        graph.run(tiles[0])
        torch.cuda.cudart().cudaProfilerStop()
        return
    times = [[], []]
    for i, tile in enumerate(tiles):
        enc = m.compress(tile)
        ref = m.decompress(**enc)['x_hat']
        torch.cuda.synchronize()
        for j, fn in enumerate((split, graph.run)):
            start = time.perf_counter()
            y, z, img = fn(tile)
            ms = (time.perf_counter() - start) * 1000
            times[j].append(ms)
            print(i, ('split', 'single')[j], round(ms, 3),
                  [[y], [z]] == enc['strings'], torch.equal(ref, img), flush=True)
    print("medians", *(median(t) for t in times))


if __name__ == "__main__":
    main()

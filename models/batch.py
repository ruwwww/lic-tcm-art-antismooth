"""Bounded CUDA graph pipeline for independent FP16 LIC-TCM tiles."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice

import torch

from . import array_ans


_CAPTURE_STREAMS = {}


def _capture_stream(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _CAPTURE_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _CAPTURE_STREAMS[index] = stream
    return stream


class _Graph:
    def __init__(self, fn):
        current = torch.cuda.current_stream()
        stream = _capture_stream(current.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = fn()
        current.wait_stream(stream)
        self.graph.replay()

    def __call__(self):
        self.graph.replay()
        return self.output


def _pinned(tensor):
    return torch.empty_like(tensor, device="cpu", pin_memory=True)


class _Reader:
    """Each tile needs independent side information and a sequential rANS state."""

    def __init__(self, codec):
        model = codec.model
        self.z = torch.zeros_like(codec.z_indexes, device=codec.device)
        self.graphs = []
        y_shape = tuple(n * 4 for n in codec.shape)
        self.symbols = torch.zeros((1, model.M // model.num_slices, *y_shape),
                                   dtype=torch.int32, device=codec.device)
        self.indexes = _pinned(self.symbols)
        self.ready = torch.cuda.Event()
        slices = []

        def first():
            z_hat = self.z + model.entropy_bottleneck._get_medians()
            scales = model.h_scale_s(z_hat)
            means = model.h_mean_s(z_hat)
            return means, scales, model._predict_slice(0, [], means, scales, y_shape)

        self.graphs.append(_Graph(first))
        means, scales, pred = self.graphs[0].output

        # Capture the refinement of slice i together with prediction for i+1.
        # All references are bound during capture, never during replay.
        for i in range(model.num_slices):
            context, mu, indexes = pred
            self.graphs[-1].indexes = indexes

            def advance():
                values = model.gaussian_conditional.dequantize(self.symbols, mu)
                part = model._refine_slice(i, context, values)
                if i + 1 == model.num_slices:
                    return part, torch.cat(slices + [part], 1)
                return part, model._predict_slice(i + 1, slices + [part], means, scales, y_shape)

            graph = _Graph(advance)
            self.graphs.append(graph)
            part, pred = graph.output
            slices.append(part)

    def predict(self, i):
        graph = self.graphs[i]
        graph()
        self.indexes.copy_(graph.indexes, non_blocking=True)
        self.ready.record()

    def read(self):
        self.ready.synchronize()
        values = self.decoder.decode(self.indexes)
        self.symbols.copy_(values, non_blocking=True)


class TileCodec:
    """One frozen CUDA model and one padded tile size per session.

    Use on a single stream with one active iterator. Build after loading weights,
    model.eval(), update(force=True) and enable_mixed_transforms(torch.float16).
    Rebuild after changing model parameters, CDFs or precision.
    """

    @torch.inference_mode()
    def __init__(self, model, size=(1024, 1024), *, fused=True):
        self.device = next(model.parameters()).device
        if self.device.type != "cuda" or model.training or model.transform_dtype != torch.float16:
            raise ValueError("TileCodec requires a CUDA model in eval mode with FP16 transforms")
        if len(size) != 2 or any(n <= 0 or n % 512 for n in size):
            raise ValueError("Tile dimensions must be positive multiples of 512")
        self.analysis, self.decoder = model.g_a, model.g_s
        if fused and model.g_a[0].conv1.out_channels == 256 and tuple(model.head_dim) == (8, 16, 32, 32, 16, 8):
            from .fused_transforms import transform
            self.analysis = partial(transform, model.g_a)
            self.decoder = partial(transform, model.g_s)
        self.stream = torch.cuda.current_stream(self.device)
        self.model = model
        self.size = tuple(size)
        self.shape = torch.Size(n // 64 for n in size)
        self.y_tables = array_ans.tables(model.gaussian_conditional)
        self.z_tables = array_ans.tables(model.entropy_bottleneck)
        if not self.y_tables[0].size or not self.z_tables[0].size:
            raise ValueError("Call model.update(force=True) before creating a session")
        self.z_indexes = model.entropy_bottleneck._build_indexes((1, model.entropy_bottleneck.channels, *self.shape))
        self.encoder = None
        self.synthesis = None
        self.readers = []
        self.inverse = None

    def _check_stream(self):
        if torch.is_autocast_enabled():
            raise RuntimeError("TileCodec controls autocast to keep entropy predictions in FP32")
        if torch.cuda.current_device() != self.device.index or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use the same CUDA device and stream that created TileCodec")

    def _analysis(self):
        m = self.model
        y = m.image_transform(self.analysis, self.input)
        z = m.h_a(y)
        medians = m.entropy_bottleneck._get_medians()
        z_symbols = m.entropy_bottleneck.quantize(z, "symbols", medians)
        # Reconstruct z directly. Entropy coding is lossless on these integers.
        symbols, indexes = m._encode_slices(y, z_symbols + medians)
        return symbols, indexes, z_symbols

    def _encode_cpu(self, event, symbols, indexes, z):
        event.synchronize()
        y_string = array_ans.encode(symbols, indexes, self.y_tables, array_ans.reciprocal_tables())
        z_string = array_ans.encode(z.flatten(), self.z_indexes.flatten(), self.z_tables)
        # The demo serializes a distinct torch.Size per tile. Reusing the same
        # object changes pickle memoization and hence the container bytes.
        return {"strings": [[y_string], [z_string]], "shape": z.shape[-2:]}

    @torch.inference_mode()
    def compress_many(self, tiles):
        """Yield ordinary TCM streams in order with at most two tiles in flight."""
        self._check_stream()
        pending = deque()
        with ThreadPoolExecutor(max_workers=1) as worker:
            for tile in tiles:
                if tuple(tile.shape) != (1, 3, *self.size) or tile.dtype != torch.float32:
                    raise ValueError(f"Expected float32 RGB input of shape (1, 3, {self.size})")
                if self.encoder is None:
                    self.input = torch.empty(tile.shape, device=self.device)
                    self.input.copy_(tile)
                    self.encoder = _Graph(self._analysis)
                    outputs = self.encoder.output
                else:
                    self.input.copy_(tile, non_blocking=True)
                    outputs = self.encoder()
                buffers = [_pinned(t).copy_(t, non_blocking=True) for t in outputs]
                ready = torch.cuda.current_stream().record_event()
                pending.append(worker.submit(self._encode_cpu, ready, *buffers))
                if len(pending) == 2:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    def _synthesize(self):
        return self.model.image_transform(self.decoder, self.latent).clamp_(0, 1)

    @torch.inference_mode()
    def decompress_many(self, items):
        """Interleave slice prediction across pairs, yielding independent GPU tensors."""
        self._check_stream()
        it = iter(items)
        while batch := list(islice(it, 2)):
            if self.inverse is None:
                self.inverse = array_ans.inverse_cdf(self.y_tables)
            while len(self.readers) < len(batch):
                self.readers.append(_Reader(self))
            active = self.readers[:len(batch)]
            for reader, item in zip(active, batch):
                if tuple(item["shape"]) != tuple(self.shape):
                    raise ValueError(f"Expected z shape {self.shape}")
                (y,), (z,) = item["strings"]
                reader.decoder = array_ans.Decoder(y, self.y_tables, self.inverse)
                z_symbols = array_ans.Decoder(z, self.z_tables).decode(self.z_indexes)
                reader.z.copy_(z_symbols, non_blocking=True)
                reader.predict(0)
            for i in range(1, self.model.num_slices):
                for reader in active:
                    reader.read()
                    reader.predict(i)
            for reader in active:
                reader.read()
                _, latent = reader.graphs[-1]()
                if self.synthesis is None:
                    self.latent = latent.clone()
                    self.synthesis = _Graph(self._synthesize)
                    output = self.synthesis.output
                else:
                    self.latent.copy_(latent)
                    output = self.synthesis()
                yield output.clone()

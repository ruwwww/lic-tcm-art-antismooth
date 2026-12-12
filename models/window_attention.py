"""Fused 8x8 window attention for mixed-precision inference."""

import triton
import triton.language as tl


@triton.jit
def _attention(QKV, Bias, Out, rows, cols, scale,
               HEADS: tl.constexpr, DIM: tl.constexpr, SHIFT: tl.constexpr, SPATIAL: tl.constexpr):
    # One program per window and head. Scores and probabilities stay on chip.
    # Schedule neighboring heads together. Their QKV vectors occupy
    # adjacent bytes in the same cache lines for the entire window.
    window = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    channels: tl.constexpr = HEADS * DIM
    token = tl.arange(0, 64)
    d = tl.arange(0, tl.constexpr(max(DIM, 16)))
    if SPATIAL:
        # Read and write the original NHWC image directly. Shifted windows wrap
        # spatially but still use the same cyclic boundary mask below.
        shift: tl.constexpr = 4 if SHIFT else 0
        y = (window // cols * 8 + token // 8 + shift) % (rows * 8)
        x = (window % cols * 8 + token % 8 + shift) % (cols * 8)
        pixel = y * (cols * 8) + x
    else:
        pixel = window * 64 + token
    offsets = pixel[:, None] * (3 * channels) + head * DIM + d[None, :]
    q = tl.load(QKV + offsets, d[None, :] < DIM, other=0.0)
    k = tl.load(QKV + channels + offsets, d[None, :] < DIM, other=0.0)
    v = tl.load(QKV + 2 * channels + offsets, d[None, :] < DIM, other=0.0)
    bias = tl.load(Bias + head * 4096 + token[:, None] * 64 + token[None, :])
    scores = tl.dot(q, tl.trans(k)) * scale + bias
    if SHIFT:
        # Only windows crossing the cyclic boundary need masking.
        bottom = window // cols % rows == rows - 1
        right = window % cols == cols - 1
        group = tl.where(bottom, token // 32 * 2, 0) + tl.where(right, token % 8 // 4, 0)
        scores = tl.where(group[:, None] == group[None, :], scores, -float("inf"))
    weights = tl.softmax(scores, dim=1, keep_dims=True)
    output = tl.dot(weights.to(v.dtype), v)
    dest = pixel[:, None] * channels + head * DIM + d[None, :]
    tl.store(Out + dest, output, d[None, :] < DIM)


def attention(qkv, bias, rows, cols, shift, *, spatial=False):
    batch, windows, tokens, width = qkv.shape
    if spatial and (batch != 1 or windows != rows * 8 or tokens != cols * 8):
        raise ValueError("Spatial attention expects one NHWC image")
    heads = bias.shape[0]
    dim = width // (3 * heads)
    out = qkv.new_empty((batch, windows, tokens, width // 3))
    _attention[(batch * rows * cols * heads,)](
        qkv.contiguous(), bias.contiguous(), out, rows, cols, dim ** -0.5,
        heads, dim, shift, spatial, num_warps=2
    )
    return out

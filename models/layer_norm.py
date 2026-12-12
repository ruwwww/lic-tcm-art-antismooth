"""Fused N128 LayerNorm for the FP16 transformer's linear inputs."""
import triton
import triton.language as tl


@triton.jit
def _peer(x, distance: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=f,f,r", args=[x, tl.full((), distance, tl.int32)],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _layer_norm(X, Other, Gamma, Beta, Y, Residual, Conv, eps, SPLIT: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    dst = row * 128 + col
    if SPLIT:
        # Split the NHWC projection and add its bias. Feed cuDNN a packed
        # CNN branch while normalizing the other branch for attention.
        src = row * 256 + col
        tl.store(Conv + dst, tl.load(X + src) + tl.load(Other + col))
        x = tl.load(X + src + 128) + tl.load(Other + col + 128)
    else:
        x = tl.load(X + dst) + tl.load(Other + dst)
    tl.store(Residual + dst, x)
    # Match PyTorch's vectorized FP32 Welford order for 128 channels.
    # Each lane handles four adjacent values. The other three warps in
    # the generic implementation contribute zero samples.
    f = x.to(tl.float32)
    even, odd = tl.split(tl.reshape(f, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    mean = a
    m2 = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(3):
        value = (b, c, d)[i]
        delta = value - mean
        mean = tl.fma(delta, 1.0 / (i + 2), mean)
        m2 = tl.fma(delta, value - mean, m2)
    for i in tl.static_range(5):
        other = _peer(mean, 16 >> i)
        other_m2 = _peer(m2, 16 >> i)
        delta = mean - other
        mean = (mean + other) * 0.5
        m2 = (m2 + other_m2) + delta * delta * (2 << i)
    # XOR peers leave the same statistics in every lane. Each merge
    # has equal sample counts and is symmetric in its two inputs.
    inv = tl.rsqrt(m2 * (1.0 / 128) + eps)
    mu = tl.reshape(tl.broadcast_to(mean[:, None], (32, 4)), (128,))
    rstd = tl.reshape(tl.broadcast_to(inv[:, None], (32, 4)), (128,))
    y = tl.fma((f - mu) * rstd, tl.load(Gamma + col), tl.load(Beta + col))
    tl.store(Y + dst, y)

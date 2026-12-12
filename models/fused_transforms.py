"""FP16 image transforms for batch-one, channels-last CUDA graph capture."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from compressai.layers import ResidualBlockUpsample, ResidualBlockWithStride

from .layer_norm import _layer_norm
from .tcm import ConvTransBlock
from .window_attention import attention


@triton.jit
def _shuffle(X, Bias, Y, Data, DataBias, Norm, Beta, W: tl.constexpr, C: tl.constexpr, ADD: tl.constexpr):
    # One source pixel contains four adjacent values per channel. Transpose
    # them in registers and store a contiguous channel vector per output pixel.
    pid = tl.program_id(0)
    src = tl.arange(0, C * 4)
    values = tl.load(X + pid * (C * 4) + src) + tl.load(Bias + src)
    values = tl.trans(tl.reshape(values, (C, 4)))
    sub = tl.arange(0, 4)
    pix = (pid // W * 2 + sub // 2) * (2 * W) + (pid % W * 2 + sub % 2)
    dst = pix[:, None] * C + tl.arange(0, C)[None, :]
    if ADD:
        ch = tl.arange(0, C)
        data = tl.load(Data + dst) + tl.load(DataBias + ch)[None, :]
        norm = tl.load(Norm + dst) + tl.load(Beta + ch)[None, :]
        product = data * tl.sqrt_rn(norm.to(tl.float32)).to(tl.float16)
        result = product + values
    else:
        f = values.to(tl.float32)
        result = tl.where(f > 0, f, f * 0.01)
    tl.store(Y + dst, result)


@triton.jit
def _merge(Conv, Bias, Skip, Trans, Mlp, Out, C: tl.constexpr):
    # Preserve both half-precision residual additions in the CNN branch.
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    dst = i // C * (2 * C) + i % C
    skip = tl.load(Skip + i)
    value = tl.load(Conv + i) + tl.load(Bias + i % C)
    f = value.to(tl.float32)
    activated = tl.where(f > 0, f, f * 0.01).to(tl.float16)
    tl.store(Out + dst, (activated + skip) + skip)
    tl.store(Out + dst + C, tl.load(Trans + i) + tl.load(Mlp + i))


@triton.jit
def _bias_act(X, Bias, Out, C: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    f = (tl.load(X + i) + tl.load(Bias + i % C)).to(tl.float32)
    tl.store(Out + i, tl.where(f > 0, f, f * 0.01))


@triton.jit
def _bias_skip(X, Bias, Skip, Out, C: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    value = tl.load(X + i) + tl.load(Bias + i % C)
    tl.store(Out + i, value + tl.load(Skip + i))


def _conv(layer, x):
    # cuDNN already rounds its output to FP16 before the separate bias
    # operation. Retain that boundary when fusing the following operations.
    return F.conv2d(x, layer.weight, None, layer.stride, layer.padding)


def _activated(layer, x):
    data = _conv(layer, x)
    _bias_act[(data.numel() // 1024,)](data, layer.bias.half(), data, data.size(1))
    return data


@triton.jit
def _square(X, Bias, Out, C: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    value = tl.load(X + i) + tl.load(Bias + i % C)
    tl.store(Out + i, value * value)


@triton.jit
def _normalize_add(X, Bias, Norm, Beta, Skip, SkipBias, Out, C: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    data = tl.load(X + i) + tl.load(Bias + i % C)
    norm = tl.load(Norm + i) + tl.load(Beta + i % C)
    skip = tl.load(Skip + i) + tl.load(SkipBias + i % C)
    scale = tl.rsqrt(norm.to(tl.float32))
    tl.store(Out + i, data.to(tl.float32) * scale + skip.to(tl.float32))


def _normalizer(gdn, x, bias):
    beta = gdn.beta_reparam(gdn.beta)
    gamma = gdn.gamma_reparam(gdn.gamma)[:, :, None, None]
    # Repeat the cheap bias addition in the final kernel to avoid writing
    # and rereading an entire intermediate activation.
    squared = torch.empty_like(x)
    _square[(x.numel() // 1024,)](x, bias, squared, x.size(1))
    return F.conv2d(squared, gamma), beta.half()


def _down(block, x):
    data = _conv(block.conv2, _activated(block.conv1, x))
    bias = block.conv2.bias.half()
    norm, beta = _normalizer(block.gdn, data, bias)
    skip = _conv(block.skip, x)
    out = torch.empty_like(data, dtype=torch.float32)
    _normalize_add[(out.numel() // 1024,)](
        data, bias, norm, beta, skip, block.skip.bias.half(), out, data.size(1), enable_fp_fusion=False)
    return out


def _up(block, x):
    sub = _conv(block.subpel_conv[0], x)
    _, channels, h, w = sub.shape
    c = channels // 4
    out = torch.empty((1, c, h*2, w*2), device=x.device, dtype=sub.dtype,
                      memory_format=torch.channels_last)
    _shuffle[(h*w,)](sub, block.subpel_conv[0].bias.half(), out, None, None, None, None, w, c, False)
    data = _conv(block.conv, out)
    bias = block.conv.bias.half()
    norm, beta = _normalizer(block.igdn, data, bias)
    skip = _conv(block.upsample[0], x)
    _shuffle[(h*w,)](skip, block.upsample[0].bias.half(), out, data, bias, norm, beta,
                      w, c, True, enable_fp_fusion=False)
    return out


def _mix(block, x):
    projection = _conv(block.conv1_1, x)
    _, _, h, w = projection.shape
    c = 128
    transformer = block.trans_block
    msa = transformer.msa
    trans = projection.new_empty((1, h, w, c))
    skip = torch.empty_like(trans)
    normalized = torch.empty_like(trans)
    ln = transformer.ln1
    _layer_norm[(h*w,)](projection, block.conv1_1.bias.half(), ln.weight, ln.bias,
                        normalized, trans, skip, ln.eps, True, num_warps=1, enable_fp_fusion=False)
    del projection
    cnn = block.conv_block
    conv = _conv(cnn.conv2, _activated(cnn.conv1, skip.permute(0, 3, 1, 2)))
    qkv = msa.embedding_layer(normalized)
    values = attention(qkv, msa.relative_embedding(), h // 8, w // 8,
                       msa.type != 'W', spatial=True)
    ln = transformer.ln2
    _layer_norm[(h*w,)](trans, msa.linear(values), ln.weight, ln.bias,
                        normalized, trans, None, ln.eps, False, num_warps=1, enable_fp_fusion=False)
    mlp = transformer.mlp(normalized)
    merged = torch.empty_like(x, dtype=conv.dtype)
    _merge[(conv.numel() // 1024,)](conv, cnn.conv2.bias.half(), skip, trans, mlp, merged, c)
    residual = _conv(block.conv1_2, merged)
    out = torch.empty_like(x)
    _bias_skip[(out.numel() // 1024,)](residual, block.conv1_2.bias.half(), x, out, 2 * c)
    return out


def transform(layers, x):
    """Called only for the standard N128 image transforms under FP16 autocast."""
    for layer in layers:
        if isinstance(layer, ResidualBlockUpsample):
            x = _up(layer, x)
        elif isinstance(layer, ResidualBlockWithStride):
            x = _down(layer, x)
        elif isinstance(layer, ConvTransBlock):
            x = _mix(layer, x)
        else:
            x = layer(x)
    return x

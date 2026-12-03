"""Fused inference projection from pair features to head-major attention biases."""

import math
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _project_pair_bias(
    X,
    GAMMA,
    BETA,
    WEIGHT,
    OUT,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    BATCH_STRIDE: tl.constexpr,
    QUERY_STRIDE: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    TILES_PER_BATCH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = (tile // TILES_PER_BATCH).to(tl.int64)
    rows = (tile % TILES_PER_BATCH).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    channel = tl.arange(0, C)
    head = tl.arange(0, BLOCK_HEADS)
    offset = batch * BATCH_STRIDE + rows // NK * QUERY_STRIDE + rows % NK * KEY_STRIDE
    x = tl.load(X + offset[:, None] + channel[None, :], rows[:, None] < NQ * NK, 0)
    values = x.to(tl.float32)
    mean = tl.sum(values, axis=1) / C
    centered = values - mean[:, None]
    variance = tl.sum(centered * centered, axis=1) / C
    inv_std = tl.rsqrt(variance + EPS)
    gamma = tl.load(GAMMA + channel).to(tl.float32)
    beta = tl.load(BETA + channel).to(tl.float32)
    # Match the LayerNorm output rounding before the tensor-core projection.
    normalized = (centered * inv_std[:, None] * gamma + beta).to(x.dtype)
    weight = tl.load(
        WEIGHT + head[None, :] * C + channel[:, None], head[None, :] < H, 0
    )
    projected = tl.dot(normalized, weight)
    tl.store(
        OUT + (batch * H + head[None, :]) * (NQ * NK) + rows[:, None],
        projected,
        (rows[:, None] < NQ * NK) & (head[None, :] < H),
    )


def try_project_pair_bias(z, norm, linear):
    """Return the fused BF16 bias, or decline outside the inference envelope."""
    if (
        not z.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or z.dtype != torch.bfloat16
        or z.ndim not in (3, 4)
        or z.stride(-1) != 1
        or torch.cuda.get_device_capability(z.device)[0] < 8
    ):
        return None
    deepspeed = sys.modules.get("deepspeed")
    if deepspeed is not None and deepspeed.comm.comm.is_initialized():
        return None
    nq, nk, channels = z.shape[-3:]
    heads = linear.out_features
    if (
        channels not in (16, 32, 64, 128, 256)
        or not 1 <= heads <= 32
        or nq * nk < 256**2
        or norm.c_in != (channels,)
        or linear.in_features != channels
        or linear.bias is not None
        or not linear.weight.is_contiguous()
        or any(t.device != z.device for t in (norm.weight, norm.bias, linear.weight))
        or any(
            t.dtype not in (torch.bfloat16, torch.float32)
            for t in (norm.weight, norm.bias, linear.weight)
        )
    ):
        return None
    autocast = torch.is_autocast_enabled("cuda")
    if (autocast and torch.get_autocast_dtype("cuda") != z.dtype) or (
        not autocast and linear.weight.dtype != z.dtype
    ):
        return None
    batches = math.prod(z.shape[:-3])
    block_rows = 32
    tiles = triton.cdiv(nq * nk, block_rows)
    if not 0 < batches * tiles < 2**31:
        return None
    bias = z.new_empty((*z.shape[:-3], heads, nq, nk))
    with torch.cuda.device(z.device):
        _project_pair_bias[(batches * tiles,)](
            z,
            norm.weight.to(z.dtype).contiguous(),
            norm.bias.to(z.dtype).contiguous(),
            linear.weight.to(z.dtype),
            bias,
            nq,
            nk,
            channels,
            heads,
            z.stride(0) if z.ndim == 4 else 0,
            z.stride(-3),
            z.stride(-2),
            norm.eps,
            tiles,
            block_rows,
            max(16, triton.next_power_of_2(heads)),
            num_warps=4,
            enable_fp_fusion=True,
        )
    return bias

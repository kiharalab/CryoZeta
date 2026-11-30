"""BF16 inference projections that keep LayerNorm and GEMM tiles on chip."""

import torch
import triton
import triton.language as tl


@triton.jit
def layer_norm(values, weight, bias, eps, WIDTH: tl.constexpr):
    centered = values - (tl.sum(values, axis=1) / WIDTH)[:, None]
    variance = tl.sum(centered * centered, axis=1) / WIDTH
    return (
        centered * tl.rsqrt(variance + eps)[:, None] * weight[None, :] + bias[None, :]
    )


@triton.jit
def project(values, weight, K: tl.constexpr, N: tl.constexpr):
    channels = tl.arange(0, K)
    outputs = tl.arange(0, max(16, N))
    weights = tl.load(
        weight + outputs[:, None] * K + channels[None, :],
        outputs[:, None] < N,
        0,
    ).to(tl.bfloat16)
    return tl.dot(values.to(tl.bfloat16), tl.trans(weights)), outputs


@triton.jit(do_not_specialize=["rows", "stride_seq", "stride_res"])
def _opm_project(
    m,
    ln_weight,
    ln_bias,
    weight_a,
    bias_a,
    weight_b,
    bias_b,
    a,
    b,
    rows,
    stride_seq,
    stride_res,
    eps,
    SEQ: tl.constexpr,
    RES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # Walk the input in its physical row order to keep memory accesses local.
    if stride_res < stride_seq:
        seq = row // RES
        res = row % RES
    else:
        seq = row % SEQ
        res = row // SEQ
    k = tl.arange(0, 256)
    values = tl.load(
        m + (seq * stride_seq + res * stride_res)[:, None] + k[None, :],
        row[:, None] < rows,
        0,
    ).to(tl.float32)
    # nn.LayerNorm uses its original FP32 affine for BF16 inputs.
    normalized = layer_norm(
        values, tl.load(ln_weight + k), tl.load(ln_bias + k), eps, 256
    )
    if tl.program_id(1) == 0:
        weight, bias, out = weight_a, bias_a, a
    else:
        weight, bias, out = weight_b, bias_b, b
    projected, h = project(normalized, weight, 256, 128)
    projected += tl.load(bias + h).to(tl.bfloat16).to(tl.float32)[None, :]
    tl.store(
        out + (res * SEQ + seq)[:, None] * 128 + h[None, :],
        projected,
        row[:, None] < rows,
    )


def supports_bf16_fusion(x: torch.Tensor, *modules: torch.nn.Module) -> bool:
    return (
        x.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(x.device)[0] >= 8
        and (
            not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        and all(
            parameter.device == x.device
            and parameter.dtype in (torch.float32, torch.bfloat16)
            and parameter.is_contiguous()
            for module in modules
            for parameter in module.parameters(recurse=False)
        )
    )


def opm_project(m, norm, left, right) -> tuple[torch.Tensor, torch.Tensor]:
    """Project into the two contraction buffers without full normalized input."""
    n_seq, n_res, _ = m.shape
    a = m.new_empty((n_res, n_seq, 128))
    b = torch.empty_like(a)
    with torch.cuda.device(m.device):
        _opm_project[(triton.cdiv(n_seq * n_res, 16), 2)](
            m,
            norm.weight,
            norm.bias,
            left.weight.to(torch.bfloat16),
            left.bias.to(torch.bfloat16),
            right.weight.to(torch.bfloat16),
            right.bias.to(torch.bfloat16),
            a,
            b,
            n_seq * n_res,
            m.stride(0),
            m.stride(1),
            norm.eps,
            n_seq,
            n_res,
            16,
            enable_fp_fusion=False,
            num_stages=1,
        )
    return a, b

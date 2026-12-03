"""Fused output projection for the point–residue multiplicative update."""

import torch
import triton
import triton.language as tl

from cryozeta.kernels.pair_projection_triton import layer_norm, project


@triton.jit(do_not_specialize=["length"])
def _reduce_gated_pair(values, gates, out, length, OUTGOING: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * 32 + tl.arange(0, 32)
    reduction = tl.arange(0, 64)
    acc = tl.full((64, 32), 0.0, tl.float32)
    for start in range(0, length, 64):
        index = start + reduction
        if OUTGOING:
            pair = row * length + index
        else:
            pair = index.to(tl.int64) * length + row
        offset = pair[:, None] * 128 + channel[None, :]
        valid = index[:, None] < length
        value = tl.load(values + offset, valid, other=0).to(tl.float32)
        gate = tl.load(gates + offset, valid, other=0).to(tl.float32)
        product = (value * gate).to(out.dtype.element_ty).to(tl.float32)
        acc += product
    tl.store(out + row * 128 + channel, tl.sum(acc, axis=0))


def reduce_gated_pair(values, gates, *, outgoing):
    """Multiply and reduce a contiguous square pair activation by one pair axis."""
    length = values.shape[0]
    # CUDA autocast converts the gated product before the reference einsum.
    dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else torch.promote_types(values.dtype, gates.dtype)
    )
    output = values.new_empty((length, 128), dtype=dtype)
    with torch.cuda.device(values.device):
        _reduce_gated_pair[(length, 4)](
            values, gates, output, length, outgoing, enable_fp_fusion=False
        )
    return output


@triton.jit(do_not_specialize=["rows"])
def _point_residue_update(
    left,
    right,
    ln_weight,
    ln_bias,
    weight,
    bias,
    residual,
    rows,
    eps,
    N_RES: tl.constexpr,
    OUTER_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 128)
    a = tl.load(
        left + (row // N_RES)[:, None] * 128 + k[None, :], row[:, None] < rows, 0
    )
    b = tl.load(
        right + (row % N_RES)[:, None] * 128 + k[None, :], row[:, None] < rows, 0
    )
    outer = a.to(tl.float32) * b.to(tl.float32)
    scale = tl.load(ln_weight + k)
    offset = tl.load(ln_bias + k)
    if OUTER_BF16:
        outer = outer.to(tl.bfloat16).to(tl.float32)
        scale = scale.to(tl.bfloat16).to(tl.float32)
        offset = offset.to(tl.bfloat16).to(tl.float32)
    normalized = layer_norm(outer, scale, offset, eps, 128)
    update, h = project(normalized, weight, 128, 256)
    update += tl.load(bias + h).to(tl.bfloat16).to(tl.float32)[None, :]
    dest = residual + row[:, None] * 256 + h[None, :]
    prev = tl.load(dest, row[:, None] < rows, 0).to(tl.float32)
    tl.store(dest, prev + update.to(tl.bfloat16).to(tl.float32), row[:, None] < rows)


def add_point_residue_update(left, right, norm, linear, residual):
    """Fuse the featurewise outer product, norm, projection, and in-place add."""
    n_points, n_res = residual.shape[:2]
    rows = n_points * n_res
    with torch.cuda.device(residual.device):
        try:
            _point_residue_update[(triton.cdiv(rows, 16),)](
                left,
                right,
                norm.weight,
                norm.bias,
                linear.weight,
                linear.bias,
                residual,
                rows,
                norm.eps,
                n_res,
                left.dtype == right.dtype == torch.bfloat16,
                16,
                enable_fp_fusion=False,
                num_stages=1,
            )
        finally:
            torch.autograd.graph.increment_version(residual)
    return residual

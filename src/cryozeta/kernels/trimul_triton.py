"""Triton kernels for streamed BF16 triangle multiplication.

The LayerNorm and masked gate follow the previous BioKernels adaptation
(BioKernels 37e3d6e, GPL-3.0).
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm(values, scale, bias, eps):
    values = values.to(tl.float32)
    centered = values - (tl.sum(values, 1) / 128.0)[:, None]
    inv_std = tl.rsqrt(tl.sum(centered * centered, 1) / 128.0 + eps)
    return ((centered * inv_std[:, None]) * scale[None, :] + bias[None, :]).to(
        tl.bfloat16
    )


@triton.jit
def _linear(x, weight, bias, c, d):
    w = tl.load(weight + d[None, :] * 128 + c[:, None])
    b = tl.load(bias + d).to(tl.float32)
    return (tl.dot(x, w) + b[None, :]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gated(value, gate):
    sigmoid = (1 / (1 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    return (value * sigmoid).to(tl.bfloat16)


@triton.jit
def project(
    z,
    mask,
    out,
    scale,
    offset,
    pw,
    pb,
    gw,
    gb,
    length,
    start,
    height,
    leading,
    mask_i,
    mask_j,
    eps,
    TRANSPOSE: tl.constexpr,
    MASKED: tl.constexpr,
    ROWS: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    d = tl.program_id(1) * 64 + tl.arange(0, 64)
    c = tl.arange(0, 128)
    row, k = pos // leading, pos % leading
    i, j = row + start, k
    if TRANSPOSE:
        i, j = j, i
    valid = (row < height) & (k < length)
    x = tl.load(z + (i * length + j)[:, None] * 128 + c[None, :], valid[:, None], 0)
    norm = _layer_norm(x, tl.load(scale + c), tl.load(offset + c), eps)
    value = _linear(norm, pw, pb, c, d)
    gate = _linear(norm, gw, gb, c, d)
    result = _gated(value, gate)
    if MASKED:
        keep = tl.load(mask + i * mask_i + j * mask_j, valid, 0).to(tl.float32)
        result = (result.to(tl.float32) * keep[:, None]).to(tl.bfloat16)
    # Explicit zeros in K padding let contraction load full aligned tiles.
    result = tl.where(k[:, None] < length, result, 0).to(tl.bfloat16)
    tl.store(
        out + pos[:, None] + (d.to(tl.int64) * height * leading)[None, :],
        result,
        (row < height)[:, None],
    )


@triton.jit
def contract(
    streamed,
    full,
    out,
    length,
    height,
    leading,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    m = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * N + tl.arange(0, N)
    ch = tl.program_id(2).to(tl.int64)
    k = tl.arange(0, K)
    a = streamed + (ch * height + m[:, None]) * leading + k[None, :]
    b = full + (ch * length + n[None, :]) * leading + k[:, None]
    accum = tl.full((M, N), 0, tl.float32)
    for _ in range(leading // K):
        av = tl.load(a, (m < height)[:, None], 0)
        bv = tl.load(b, (n < length)[None, :], 0)
        accum = tl.dot(av, bv, accum)
        a += K
        b += K
    tl.store(
        out + (ch * height + m[:, None]) * length + n[None, :],
        accum.to(tl.bfloat16),
        (m < height)[:, None] & (n < length)[None, :],
    )


@triton.jit
def writeback(
    z,
    contracted,
    out,
    in_scale,
    in_bias,
    out_scale,
    out_bias,
    pw,
    pb,
    gw,
    gb,
    length,
    start,
    height,
    in_eps,
    out_eps,
    TRANSPOSE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    ROWS: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 128)
    i, j = pos // length + start, pos % length
    if TRANSPOSE:
        i, j = j, i
    valid = pos[:, None] < height * length
    z_offset = (i * length + j)[:, None] * 128 + c[None, :]
    x = tl.load(z + z_offset, valid, 0)
    y = tl.load(
        contracted + pos[:, None] + (c.to(tl.int64) * height * length)[None, :],
        valid,
        0,
    )
    norm_y = _layer_norm(y, tl.load(out_scale + c), tl.load(out_bias + c), out_eps)
    norm_x = _layer_norm(x, tl.load(in_scale + c), tl.load(in_bias + c), in_eps)
    value = _linear(norm_y, pw, pb, c, c)
    gate = _linear(norm_x, gw, gb, c, c)
    update = _gated(value, gate)
    if RESIDUAL:
        update = (x.to(tl.float32) + update.to(tl.float32)).to(tl.bfloat16)
    # Each program owns every channel of its output pairs, so it can safely alias z.
    tl.store(out + z_offset, update, valid)


_WIDTH = 128
_CONTRACT_TILE = 32
_K_TILE = 64
_TILE_BUFFER_BYTES = 64 * 2**20


def _bf16_parameters(layer):
    return tuple(
        value.to(torch.bfloat16).contiguous() for value in (layer.weight, layer.bias)
    )


def _trimul(module, z, mask, *, inplace, residual):
    length = z.shape[-2]
    leading = triton.cdiv(length, _K_TILE) * _K_TILE
    # Cap each slab buffer at 64 MiB, unless a single stripe needs more.
    height = max(1, _TILE_BUFFER_BYTES // (_WIDTH * leading * z.element_size()))
    if height >= _CONTRACT_TILE:
        height -= height % _CONTRACT_TILE
    height = min(length, height, 128)
    in_affine = _bf16_parameters(module.layer_norm_in)
    out_affine = _bf16_parameters(module.layer_norm_out)
    output_weights = (
        *_bf16_parameters(module.linear_z),
        *_bf16_parameters(module.linear_g),
    )
    if module._outgoing:
        full_layers = (module.linear_b_p, module.linear_b_g)
        stream_layers = (module.linear_a_p, module.linear_a_g)
    else:
        full_layers = (module.linear_a_p, module.linear_a_g)
        stream_layers = (module.linear_b_p, module.linear_b_g)
    full_weights = tuple(p for layer in full_layers for p in _bf16_parameters(layer))
    stream_weights = tuple(
        p for layer in stream_layers for p in _bf16_parameters(layer)
    )
    mask_strides = (0, 0) if mask is None else mask.stride()[-2:]
    mask_ptr = z if mask is None else mask

    def pack(out, start, count, weights):
        project[(triton.cdiv(count * leading, 32), 2)](
            z,
            mask_ptr,
            out,
            *in_affine,
            *weights,
            length,
            start,
            count,
            leading,
            *mask_strides,
            module.layer_norm_in.eps,
            not module._outgoing,
            mask is not None,
            32,
            enable_fp_fusion=False,
        )

    full = z.new_empty((_WIDTH, length, leading))
    pack(full, 0, length, full_weights)
    streamed = z.new_empty((_WIDTH, height, leading))
    contracted = z.new_empty((_WIDTH, height, length))
    output = z if inplace else torch.empty_like(z)
    # Outgoing streams rows of A and writes output rows. Incoming streams
    # columns of B and writes output columns. Each future slab still sees its
    # original z, and the other operand was packed before the first write.
    for start in range(0, length, height):
        count = min(height, length - start)
        pack(streamed, start, count, stream_weights)
        contract[(triton.cdiv(count, _CONTRACT_TILE), triton.cdiv(length, 64), _WIDTH)](
            streamed,
            full,
            contracted,
            length,
            count,
            leading,
            _CONTRACT_TILE,
            64,
            _K_TILE,
        )
        if inplace and start == 0:
            # An error in a later slab must still expose the first write to aliases.
            torch.autograd.graph.increment_version(z)
        writeback[(triton.cdiv(count * length, 16),)](
            z,
            contracted,
            output,
            *in_affine,
            *out_affine,
            *output_weights,
            length,
            start,
            count,
            module.layer_norm_in.eps,
            module.layer_norm_out.eps,
            not module._outgoing,
            residual,
            16,
            enable_fp_fusion=False,
        )
    return output


def try_trimul(module, z, mask, *, inplace, residual):
    """Try the streamed forward path for one contiguous 128-channel pair grid."""
    if (
        z.ndim < 3
        or z.shape[-3] != z.shape[-2]
        or z.numel() != z.shape[-2] ** 2 * _WIDTH
        or z.shape[-2] < 128
        or z.shape[-1] != _WIDTH
        or module.c_z != _WIDTH
        or module.c_hidden != _WIDTH
        or not z.is_cuda
        or not z.is_contiguous()
        or (inplace and z.is_inference() and not torch.is_inference_mode_enabled())
        or z.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        # BF16 Tensor Core dot products require Ampere or later.
        or torch.cuda.get_device_capability(z.device)[0] < 8
        or (
            mask is not None
            and (
                mask.shape != z.shape[:-1]
                or mask.device != z.device
                or mask.dtype
                not in (torch.bool, torch.bfloat16, torch.float16, torch.float32)
            )
        )
    ):
        return None
    # An aliased mask can read z at a different position than the current slab.
    if inplace and mask is not None and torch._C._overlaps(z, mask):
        inplace = False
    with torch.cuda.device(z.device):
        return _trimul(module, z, mask, inplace=inplace, residual=residual)


# The tiled normalization and masked gate are adapted from BioKernels
# 37e3d6e (GPL-3.0), including its strided LayerNorm refinement.
@triton.jit
def _norm_forward(
    x,
    weight,
    bias,
    out,
    rows,
    row_stride,
    col_stride,
    eps,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, WIDTH)
    valid = row[:, None] < rows
    values = tl.load(
        x + row[:, None] * row_stride + col[None, :] * col_stride, valid, 0
    ).to(tl.float32)
    centered = values - (tl.sum(values, axis=1) / WIDTH)[:, None]
    variance = tl.sum(centered * centered, axis=1) / WIDTH
    scale = tl.load(weight + col).to(tl.float32)
    offset = tl.load(bias + col).to(tl.float32)
    result = centered * tl.rsqrt(variance + eps)[:, None]
    tl.store(out + row[:, None] * WIDTH + col[None, :], result * scale + offset, valid)


@triton.jit(do_not_specialize=["count"])
def _gate_forward(
    value,
    gate,
    mask,
    out,
    count,
    WIDTH: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    p = tl.load(value + index, valid, 0).to(tl.float32)
    g = tl.load(gate + index, valid, 0).to(tl.float32)
    sigmoid = (1 / (1 + tl.exp(-g))).to(gate.dtype.element_ty).to(tl.float32)
    result = p * sigmoid
    if MASKED:
        keep = tl.load(mask + index // WIDTH, valid, 0).to(tl.float32)
        result = result.to(value.dtype.element_ty).to(tl.float32) * keep
    tl.store(out + index, result, valid)


def _normalize(x, norm, affine):
    rows, width = x.shape
    out = x.new_empty((rows, width))
    _norm_forward[(triton.cdiv(rows, 16),)](
        x,
        *affine,
        out,
        rows,
        *x.stride(),
        norm.eps,
        width,
        16,
    )
    return out


def _gate(value, gate, mask, out):
    _gate_forward[(triton.cdiv(value.numel(), 512),)](
        value,
        gate,
        value if mask is None else mask,
        out,
        value.numel(),
        value.shape[-1],
        mask is not None,
        512,
        enable_fp_fusion=False,
    )


def _contract(a, b, outgoing):
    # Each contraction consumes its destination before overwriting it. The full
    # reduction dimension stays in every GEMM, including the last partial tile.
    width, length, _ = a.shape
    scratch = min(
        256 * 2**20, torch.cuda.get_device_properties(a.device).total_memory // 64
    )
    limit = max(1, scratch // (width * length * a.element_size()))
    block = 1 << (limit.bit_length() - 1)
    if outgoing:
        right = b.transpose(-1, -2)
        for start in range(0, length, block):
            dest = a[:, start : start + block, :]
            dest.copy_(torch.bmm(dest, right))
        return a
    left = a.transpose(-1, -2)
    for start in range(0, length, block):
        dest = b[:, :, start : start + block]
        dest.copy_(torch.bmm(left, dest))
    return b


def _tiled_trimul(module, z, mask, *, residual):
    length, _, width = z.shape[-3:]
    rows = length * length
    x = z.view(rows, width)
    mask = None if mask is None else mask.reshape(-1).contiguous()
    affine_in = tuple(
        p.to(z.dtype).contiguous()
        for p in (module.layer_norm_in.weight, module.layer_norm_in.bias)
    )
    affine_out = tuple(
        p.to(z.dtype).contiguous()
        for p in (module.layer_norm_out.weight, module.layer_norm_out.bias)
    )
    # Project the two operands together, then copy each into its own contraction buffer.
    p_weight = torch.cat((module.linear_a_p.weight, module.linear_b_p.weight))
    p_bias = torch.cat((module.linear_a_p.bias, module.linear_b_p.bias))
    g_weight = torch.cat((module.linear_a_g.weight, module.linear_b_g.weight))
    g_bias = torch.cat((module.linear_a_g.bias, module.linear_b_g.bias))
    a, b = (z.new_empty((width, rows)) for _ in range(2))
    tile_rows = (32 * 2**20) // (2 * width * z.element_size())
    for start in range(0, rows, tile_rows):
        tile = slice(start, start + tile_rows)
        norm = _normalize(x[tile], module.layer_norm_in, affine_in)
        value = F.linear(norm, p_weight, p_bias)
        gate = F.linear(norm, g_weight, g_bias)
        _gate(value, gate, None if mask is None else mask[tile], value)
        a[:, tile].copy_(value[:, :width].T)
        b[:, tile].copy_(value[:, width:].T)
        del norm, value, gate

    contracted = _contract(
        a.view(width, length, length), b.view(width, length, length), module._outgoing
    )
    del a, b
    contracted = contracted.view(width, rows).T
    out = torch.empty_like(x)
    for start in range(0, rows, 2 * tile_rows):
        tile = slice(start, start + 2 * tile_rows)
        value = module.linear_z(
            _normalize(contracted[tile], module.layer_norm_out, affine_out)
        )
        gate = module.linear_g(_normalize(x[tile], module.layer_norm_in, affine_in))
        _gate(value, gate, None, out[tile])
        del value, gate
    if residual:
        out.add_(x)
    return out.view_as(z)


def try_tiled_trimul(module, z, mask, *, residual):
    """Try the BF16 forward path for a single contiguous pair activation."""
    if (
        z.ndim < 3
        or z.shape[-3] != z.shape[-2]
        or z.numel() != z.shape[-2] ** 2 * 128
        or not 128 <= z.shape[-2] <= 4096
        or z.shape[-1] != 128
        or module.c_z != 128
        or module.c_hidden != 128
        or not z.is_cuda
        or not z.is_contiguous()
        or z.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        # BF16 contractions require Ampere or newer.
        or torch.cuda.get_device_capability(z.device)[0] < 8
        or (
            mask is not None and (mask.shape != z.shape[:-1] or mask.device != z.device)
        )
    ):
        return None
    with torch.cuda.device(z.device):
        return _tiled_trimul(module, z, mask, residual=residual)

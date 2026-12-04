"""Portable SM80+ Triton kernels for InterMultiplicativeUpdate (outgoing & incoming).

Fuses pair LayerNorm, value projection, optional mask, sigmoid gate projection,
and pair-axis reduction into a single streaming kernel that never materializes
[L, L, C_hidden] intermediates, followed by a fused outer-product, output
LayerNorm, linear projection, and optional in-place residual kernel.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-CUDA builds
    triton = None
    tl = None


if triton is not None:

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

    @triton.jit(
        do_not_specialize=[
            "length",
            "pair_si",
            "pair_sj",
            "mask_si",
            "mask_sj",
        ]
    )
    def _fused_project_gate_reduce(
        PAIR_ptr,
        MASK_ptr,
        LN_W_ptr,
        LN_B_ptr,
        WP_ptr,
        BP_ptr,
        WG_ptr,
        BG_ptr,
        OUT_ptr,
        length,
        pair_si,
        pair_sj,
        mask_si,
        mask_sj,
        eps,
        CIN: tl.constexpr,
        CIN_P2: tl.constexpr,
        CH: tl.constexpr,
        CH_P2: tl.constexpr,
        BLOCK_J: tl.constexpr,
        OUTGOING: tl.constexpr,
        HAS_MASK: tl.constexpr,
        MASK_FP32: tl.constexpr,
        LN_BF16_AFFINE: tl.constexpr,
        HAS_BP: tl.constexpr,
        HAS_BG: tl.constexpr,
        DOT_BF16: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, CIN_P2)
        h = tl.arange(0, CH_P2)
        valid_c = c < CIN
        valid_h = h < CH
        j_off = tl.arange(0, BLOCK_J)

        dot_dtype: tl.constexpr = tl.bfloat16 if DOT_BF16 else tl.float32

        # Load affine & biases once per CTA.
        if LN_BF16_AFFINE:
            ln_w = (
                tl.load(LN_W_ptr + c, mask=valid_c, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            ln_b = (
                tl.load(LN_B_ptr + c, mask=valid_c, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        else:
            ln_w = tl.load(LN_W_ptr + c, mask=valid_c, other=0.0).to(tl.float32)
            ln_b = tl.load(LN_B_ptr + c, mask=valid_c, other=0.0).to(tl.float32)

        if HAS_BP:
            bp = (
                tl.load(BP_ptr + h, mask=valid_h, other=0.0)
                .to(dot_dtype)
                .to(tl.float32)
            )
        if HAS_BG:
            bg = (
                tl.load(BG_ptr + h, mask=valid_h, other=0.0)
                .to(dot_dtype)
                .to(tl.float32)
            )

        acc = tl.zeros((CH_P2,), dtype=tl.float32)
        wp_ptrs = WP_ptr + h[:, None].to(tl.int64) * CIN + c[None, :]
        wg_ptrs = WG_ptr + h[:, None].to(tl.int64) * CH + h[None, :]

        for j_start in range(0, length, BLOCK_J):
            j = j_start + j_off
            valid_j = j < length
            if OUTGOING:
                pair_off = row * pair_si + j.to(tl.int64) * pair_sj
                mask_off = row * mask_si + j.to(tl.int64) * mask_sj
            else:
                pair_off = j.to(tl.int64) * pair_si + row * pair_sj
                mask_off = j.to(tl.int64) * mask_si + row * mask_sj

            x = tl.load(
                PAIR_ptr + pair_off[:, None] + c[None, :],
                mask=valid_j[:, None] & valid_c[None, :],
                other=0.0,
            ).to(tl.float32)

            mean = tl.sum(x, axis=1) / CIN
            centered = tl.where(valid_c[None, :], x - mean[:, None], 0.0)
            var = tl.sum(centered * centered, axis=1) / CIN
            rstd = tl.rsqrt(var + eps)
            xn = tl.where(
                valid_c[None, :],
                centered * rstd[:, None] * ln_w[None, :] + ln_b[None, :],
                0.0,
            ).to(dot_dtype)

            wp = tl.load(
                wp_ptrs, mask=valid_h[:, None] & valid_c[None, :], other=0.0
            ).to(dot_dtype)
            proj = tl.dot(xn, tl.trans(wp), input_precision=PRECISION)
            if HAS_BP:
                proj += bp[None, :]
            proj_rounded = proj.to(dot_dtype)

            if HAS_MASK:
                m_raw = tl.load(MASK_ptr + mask_off, mask=valid_j, other=0.0)
                if MASK_FP32:
                    x_val = proj_rounded.to(tl.float32) * m_raw.to(tl.float32)[:, None]
                    x_for_gate = x_val.to(dot_dtype)
                else:
                    x_val = (
                        proj_rounded.to(tl.float32)
                        * m_raw.to(dot_dtype).to(tl.float32)[:, None]
                    ).to(dot_dtype)
                    x_for_gate = x_val
            else:
                x_val = proj_rounded
                x_for_gate = proj_rounded

            wg = tl.load(
                wg_ptrs, mask=valid_h[:, None] & valid_h[None, :], other=0.0
            ).to(dot_dtype)
            gate_pre = tl.dot(x_for_gate, tl.trans(wg), input_precision=PRECISION)
            if HAS_BG:
                gate_pre += bg[None, :]
            gate_pre = gate_pre.to(dot_dtype).to(tl.float32)
            gate = tl.sigmoid(gate_pre).to(dot_dtype).to(tl.float32)

            if HAS_MASK and MASK_FP32:
                prod = (gate * x_val).to(OUT_ptr.dtype.element_ty).to(tl.float32)
            else:
                prod = (
                    (gate * x_val.to(tl.float32))
                    .to(OUT_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
            prod = tl.where(valid_j[:, None] & valid_h[None, :], prod, 0.0)
            acc += tl.sum(prod, axis=0)

        tl.store(OUT_ptr + row * CH + h, acc, mask=valid_h)

    @triton.jit(do_not_specialize=["rows", "n_res"])
    def _point_residue_update_kernel(
        LEFT_ptr,
        RIGHT_ptr,
        LN_W_ptr,
        LN_B_ptr,
        W_ptr,
        B_ptr,
        OUT_ptr,
        rows,
        n_res,
        eps,
        CH: tl.constexpr,
        CH_P2: tl.constexpr,
        CPZ: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        OUTER_BF16: tl.constexpr,
        DOT_BF16: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        valid_r = row < rows
        k = tl.arange(0, CH_P2)
        valid_k = k < CH

        dot_dtype: tl.constexpr = tl.bfloat16 if DOT_BF16 else tl.float32

        a = tl.load(
            LEFT_ptr + (row // n_res)[:, None] * CH + k[None, :],
            mask=valid_r[:, None] & valid_k[None, :],
            other=0.0,
        )
        b = tl.load(
            RIGHT_ptr + (row % n_res)[:, None] * CH + k[None, :],
            mask=valid_r[:, None] & valid_k[None, :],
            other=0.0,
        )
        outer = a.to(tl.float32) * b.to(tl.float32)
        scale = tl.load(LN_W_ptr + k, mask=valid_k, other=0.0)
        offset = tl.load(LN_B_ptr + k, mask=valid_k, other=0.0)
        if OUTER_BF16:
            outer = outer.to(tl.bfloat16).to(tl.float32)
            scale = scale.to(tl.bfloat16).to(tl.float32)
            offset = offset.to(tl.bfloat16).to(tl.float32)
        else:
            scale = scale.to(tl.float32)
            offset = offset.to(tl.float32)

        mean = tl.sum(outer, axis=1) / CH
        centered = tl.where(valid_k[None, :], outer - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / CH
        rstd = tl.rsqrt(var + eps)
        norm = tl.where(
            valid_k[None, :],
            centered * rstd[:, None] * scale[None, :] + offset[None, :],
            0.0,
        ).to(dot_dtype)

        for n_start in range(0, CPZ, BN):
            n = n_start + tl.arange(0, BN)
            valid_n = n < CPZ
            w = tl.load(
                W_ptr + n[:, None].to(tl.int64) * CH + k[None, :],
                mask=valid_n[:, None] & valid_k[None, :],
                other=0.0,
            ).to(dot_dtype)
            upd = tl.dot(norm, tl.trans(w), input_precision=PRECISION)
            if HAS_BIAS:
                bias = (
                    tl.load(B_ptr + n, mask=valid_n, other=0.0)
                    .to(dot_dtype)
                    .to(tl.float32)
                )
                upd += bias[None, :]
            upd_rounded = upd.to(dot_dtype).to(tl.float32)
            dest = OUT_ptr + row[:, None] * CPZ + n[None, :]
            valid = valid_r[:, None] & valid_n[None, :]
            if ADD_RESIDUAL:
                prev = tl.load(dest, mask=valid, other=0.0).to(tl.float32)
                tl.store(dest, prev + upd_rounded, mask=valid)
            else:
                tl.store(dest, upd_rounded, mask=valid)


def reduce_gated_pair(values, gates, *, outgoing):
    """Multiply and reduce a contiguous square pair activation by one pair axis."""
    length = values.shape[0]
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


def add_point_residue_update(left, right, norm, linear, residual):
    """Fuse the featurewise outer product, norm, projection, and in-place add."""
    n_points, n_res, c_pz = residual.shape
    c_hidden = left.shape[-1]
    rows = n_points * n_res
    dot_bf16 = residual.dtype == torch.bfloat16 or (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    ch_p2 = max(16, triton.next_power_of_2(c_hidden))
    props = torch.cuda.get_device_properties(residual.device)
    shared_block = props.shared_memory_per_block_optin
    if dot_bf16:
        bm, bn = (64, 128) if (64 + 128) * ch_p2 * 2 <= shared_block else (32, 64)
    else:
        bm, bn = (32, 64) if (32 + 64) * ch_p2 * 4 <= shared_block else (16, 64)
    w = linear.weight.to(torch.bfloat16 if dot_bf16 else torch.float32).contiguous()
    b = (
        linear.bias.to(torch.bfloat16 if dot_bf16 else torch.float32).contiguous()
        if linear.bias is not None
        else w
    )
    with torch.cuda.device(residual.device):
        try:
            _point_residue_update_kernel[(triton.cdiv(rows, bm),)](
                left,
                right,
                norm.weight,
                norm.bias,
                w,
                b,
                residual,
                rows,
                n_res,
                norm.eps,
                CH=c_hidden,
                CH_P2=ch_p2,
                CPZ=c_pz,
                BM=bm,
                BN=bn,
                OUTER_BF16=left.dtype == right.dtype == torch.bfloat16,
                DOT_BF16=dot_bf16,
                HAS_BIAS=linear.bias is not None,
                ADD_RESIDUAL=True,
                PRECISION="ieee",
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        finally:
            torch.autograd.graph.increment_version(residual)
    return residual


def try_inter_multiplicative_update(
    module,
    z: torch.Tensor,
    p: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    inplace_safe: bool = False,
) -> torch.Tensor | None:
    """Run full InterMultiplicativeUpdate (outgoing or incoming) in Triton.

    Streams pair LayerNorm -> linear_p -> optional mask -> linear_g -> sigmoid
    -> axis reduction without materializing [L, L, C_hidden] buffers, then
    fuses outer product -> layer_norm_out -> linear_z -> optional in-place add.
    """
    if (
        triton is None
        or not z.is_cuda
        or p.device != z.device
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or z.ndim != 3
        or p.ndim != 3
        or z.stride(-1) != 1
        or p.stride(-1) != 1
        or z.shape[0] != z.shape[1]
        or p.shape[0] != p.shape[1]
        or z.dtype != p.dtype
        or z.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None

    n_res, _, c_z = z.shape
    n_points, _, c_p = p.shape
    c_hidden = module.c_hidden
    c_pz = module.c_pz
    if (
        n_res <= 0
        or n_points <= 0
        or c_z != module.c_z
        or c_p != module.c_p
        or max(c_z, c_p, c_hidden) > 256
        or c_pz > 512
        or torch.cuda.get_device_capability(z.device)[0] < 8
    ):
        return None

    autocast = torch.is_autocast_enabled("cuda")
    if autocast:
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return None
        dot_dtype = torch.bfloat16
    else:
        dot_dtype = z.dtype

    # Check all submodules and parameters.
    submodules = (
        module.layer_norm_in_l,
        module.layer_norm_in_r,
        module.layer_norm_out,
        module.linear_l_p,
        module.linear_r_p,
        module.linear_l_g,
        module.linear_r_g,
        module.linear_z,
    )
    for lin in (
        module.linear_l_p,
        module.linear_r_p,
        module.linear_l_g,
        module.linear_r_g,
        module.linear_z,
    ):
        if getattr(lin, "precision", None) is not None:
            return None

    valid_param_dtypes = (
        (torch.float32, torch.bfloat16)
        if (autocast or z.dtype == torch.bfloat16)
        else (dot_dtype,)
    )
    all_params = [
        param for mod in submodules for param in mod.parameters(recurse=False)
    ]
    if any(
        param.device != z.device
        or not param.is_contiguous()
        or param.dtype not in valid_param_dtypes
        for param in all_params
    ):
        return None

    if mask is not None:
        if (
            mask.ndim != 2
            or mask.shape != (n_res, n_res)
            or mask.device != z.device
            or mask.dtype not in (torch.bfloat16, torch.float32, torch.bool)
        ):
            return None

    # Output dtype of z_l / z_r under autocast is dot_dtype (BF16), else promoted.
    vec_dtype_l = dot_dtype
    vec_dtype_r = (
        dot_dtype
        if autocast
        else (
            torch.promote_types(dot_dtype, mask.dtype)
            if mask is not None and mask.dtype != torch.bool
            else dot_dtype
        )
    )
    if vec_dtype_r not in (torch.bfloat16, torch.float32):
        return None

    out_dtype = dot_dtype
    all_inputs = [z, p, *all_params]
    if mask is not None:
        all_inputs.append(mask)

    write_inplace = (
        residual is not None
        and inplace_safe
        and residual.shape == (n_points, n_res, c_pz)
        and residual.dtype == out_dtype
        and residual.device == z.device
        and residual.is_contiguous()
        and (not residual.is_inference() or torch.is_inference_mode_enabled())
        and not any(torch._C._overlaps(residual, t) for t in all_inputs)
    )

    props = torch.cuda.get_device_properties(z.device)
    shared_block = props.shared_memory_per_block_optin
    dot_bf16 = dot_dtype == torch.bfloat16
    precision = "ieee"

    def _project_reduce(pair, norm, lin_p, lin_g, pair_mask, vec_dtype):
        length = pair.shape[0]
        c_in = pair.shape[-1]
        cin_p2 = max(16, triton.next_power_of_2(c_in))
        ch_p2 = max(16, triton.next_power_of_2(c_hidden))
        # Choose BLOCK_J to fit comfortably in per-block shared memory.
        elem = dot_dtype.itemsize
        block_j = 64 if dot_bf16 else 32
        while block_j > 16 and (
            (block_j * max(cin_p2, ch_p2) + ch_p2 * max(cin_p2, ch_p2)) * elem
            > shared_block
        ):
            block_j //= 2

        wp = lin_p.weight.to(dot_dtype).contiguous()
        bp = lin_p.bias.to(dot_dtype).contiguous() if lin_p.bias is not None else wp
        wg = lin_g.weight.to(dot_dtype).contiguous()
        bg = lin_g.bias.to(dot_dtype).contiguous() if lin_g.bias is not None else wg
        out = torch.empty((length, c_hidden), device=pair.device, dtype=vec_dtype)
        m_ptr = pair if pair_mask is None else pair_mask
        m_si = 0 if pair_mask is None else pair_mask.stride(0)
        m_sj = 0 if pair_mask is None else pair_mask.stride(1)
        _fused_project_gate_reduce[(length,)](
            pair,
            m_ptr,
            norm.weight,
            norm.bias,
            wp,
            bp,
            wg,
            bg,
            out,
            length,
            pair.stride(0),
            pair.stride(1),
            m_si,
            m_sj,
            norm.eps,
            CIN=c_in,
            CIN_P2=cin_p2,
            CH=c_hidden,
            CH_P2=ch_p2,
            BLOCK_J=block_j,
            OUTGOING=module._outcomming,
            HAS_MASK=pair_mask is not None,
            MASK_FP32=pair_mask is not None and pair_mask.dtype == torch.float32,
            LN_BF16_AFFINE=pair.dtype == torch.bfloat16,
            HAS_BP=lin_p.bias is not None,
            HAS_BG=lin_g.bias is not None,
            DOT_BF16=dot_bf16,
            PRECISION=precision,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return out

    with torch.cuda.device(z.device):
        z_l = _project_reduce(
            p,
            module.layer_norm_in_l,
            module.linear_l_p,
            module.linear_l_g,
            None,
            vec_dtype_l,
        )
        z_r = _project_reduce(
            z,
            module.layer_norm_in_r,
            module.linear_r_p,
            module.linear_r_g,
            mask,
            vec_dtype_r,
        )
        output = (
            residual
            if write_inplace
            else torch.empty((n_points, n_res, c_pz), device=z.device, dtype=out_dtype)
        )
        ch_p2 = max(16, triton.next_power_of_2(c_hidden))
        if dot_bf16:
            bm, bn = (64, 128) if (64 + 128) * ch_p2 * 2 <= shared_block else (32, 64)
        else:
            bm, bn = (32, 64) if (32 + 64) * ch_p2 * 4 <= shared_block else (16, 64)
        wo = module.linear_z.weight.to(dot_dtype).contiguous()
        bo = (
            module.linear_z.bias.to(dot_dtype).contiguous()
            if module.linear_z.bias is not None
            else wo
        )
        rows = n_points * n_res
        if write_inplace:
            torch.autograd.graph.increment_version(output)
        _point_residue_update_kernel[(triton.cdiv(rows, bm),)](
            z_l,
            z_r,
            module.layer_norm_out.weight,
            module.layer_norm_out.bias,
            wo,
            bo,
            output,
            rows,
            n_res,
            module.layer_norm_out.eps,
            CH=c_hidden,
            CH_P2=ch_p2,
            CPZ=c_pz,
            BM=bm,
            BN=bn,
            OUTER_BF16=z_l.dtype == z_r.dtype == torch.bfloat16,
            DOT_BF16=dot_bf16,
            HAS_BIAS=module.linear_z.bias is not None,
            ADD_RESIDUAL=write_inplace,
            PRECISION=precision,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )

    if residual is None:
        return output
    if write_inplace:
        return output
    return residual.add_(output) if inplace_safe else residual + output

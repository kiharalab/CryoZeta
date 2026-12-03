"""Portable SM80+ Triton kernels for ResidueRowAttentionWithPairBias and PointColumnAttentionWithPairBias.

Replaces PyTorch pair-bias chunking, full-tensor QKV/output allocations, and
column-attention transpose copies with a bounded-workspace streaming Triton
pipeline (pair-bias projection, fused LayerNorm + QKV projection, single-pass
online-softmax FlashAttention with shared pair bias, fused gating, and output
projection with optional strided in-place residual add).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-CUDA builds
    triton = None
    tl = None


# Bound per-chunk Q/K/V/O/xn scratch to ~128 MiB across all five buffers.
_CHUNK_SCRATCH_BUDGET_BYTES = 128 * 1024**2


if triton is not None:

    @triton.jit(do_not_specialize=["L", "L_pad", "stride_q", "stride_k"])
    def _project_pair_bias_kernel(
        Z_ptr,
        LN_W_ptr,
        LN_B_ptr,
        W_ptr,
        OUT_ptr,
        L,
        L_pad,
        stride_q,
        stride_k,
        eps,
        CZ: tl.constexpr,
        CZ_P2: tl.constexpr,
        H: tl.constexpr,
        BH: tl.constexpr,
        BM: tl.constexpr,
        LN_BF16_AFFINE: tl.constexpr,
        DOT_BF16: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        total = tl.cast(L, tl.int64) * tl.cast(L, tl.int64)
        valid_r = row < total
        q_idx = row // L
        k_idx = row % L
        c = tl.arange(0, CZ_P2)
        h = tl.arange(0, BH)
        valid_c = c < CZ
        valid_h = h < H

        dot_dtype: tl.constexpr = tl.bfloat16 if DOT_BF16 else tl.float32

        x = tl.load(
            Z_ptr + (q_idx * stride_q + k_idx * stride_k)[:, None] + c[None, :],
            mask=valid_r[:, None] & valid_c[None, :],
            other=0.0,
        ).to(tl.float32)

        mean = tl.sum(x, axis=1) / CZ
        centered = tl.where(valid_c[None, :], x - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / CZ
        rstd = tl.rsqrt(var + eps)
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

        xn = tl.where(
            valid_c[None, :],
            centered * rstd[:, None] * ln_w[None, :] + ln_b[None, :],
            0.0,
        ).to(dot_dtype)

        w = tl.load(
            W_ptr + h[:, None].to(tl.int64) * CZ + c[None, :],
            mask=valid_h[:, None] & valid_c[None, :],
            other=0.0,
        ).to(dot_dtype)
        proj = tl.dot(xn, tl.trans(w), input_precision=PRECISION).to(dot_dtype)

        head_stride = tl.cast(L, tl.int64) * tl.cast(L_pad, tl.int64)
        out_off = q_idx * L_pad + k_idx
        tl.store(
            OUT_ptr + h[None, :].to(tl.int64) * head_stride + out_off[:, None],
            proj,
            mask=valid_r[:, None] & valid_h[None, :],
        )

    @triton.jit(do_not_specialize=["r_start", "R_cur", "L", "stride_r", "stride_l"])
    def _ln_pack_kernel(
        M_ptr,
        LN_W_ptr,
        LN_B_ptr,
        XN_ptr,
        r_start,
        R_cur,
        L,
        stride_r,
        stride_l,
        eps,
        C: tl.constexpr,
        C_P2: tl.constexpr,
        BM: tl.constexpr,
        LN_BF16_AFFINE: tl.constexpr,
    ):
        idx = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        total = tl.cast(R_cur, tl.int64) * tl.cast(L, tl.int64)
        valid = idx < total
        r_loc = idx // L
        l_idx = idx % L
        r_abs = r_start + r_loc
        c = tl.arange(0, C_P2)
        valid_c = c < C

        x = tl.load(
            M_ptr + (r_abs * stride_r + l_idx * stride_l)[:, None] + c[None, :],
            mask=valid[:, None] & valid_c[None, :],
            other=0.0,
        ).to(tl.float32)
        mean = tl.sum(x, axis=1) / C
        centered = tl.where(valid_c[None, :], x - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / C
        rstd = tl.rsqrt(var + eps)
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
        xn = tl.where(
            valid_c[None, :],
            centered * rstd[:, None] * ln_w[None, :] + ln_b[None, :],
            0.0,
        )
        tl.store(
            XN_ptr + idx[:, None] * C + c[None, :],
            xn,
            mask=valid[:, None] & valid_c[None, :],
        )

    @triton.jit(do_not_specialize=["R_cur", "L"])
    def _qkv_proj_kernel(
        XN_ptr,
        WQ_ptr,
        WK_ptr,
        WV_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        R_cur,
        L,
        inv_sqrt_d,
        C: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        total = tl.cast(R_cur, tl.int64) * tl.cast(L, tl.int64)
        m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        h = tl.program_id(1).to(tl.int64)
        kind = tl.program_id(2)
        d = tl.arange(0, BD)
        valid_m = m < total
        valid_d = d < D

        if kind == 0:
            W_ptr = WQ_ptr
            OUT_ptr = Q_ptr
        elif kind == 1:
            W_ptr = WK_ptr
            OUT_ptr = K_ptr
        else:
            W_ptr = WV_ptr
            OUT_ptr = V_ptr

        out_ch = h * D + d
        acc = tl.zeros((BM, BD), dtype=tl.float32)
        rk = tl.arange(0, BK)
        for k_start in range(0, C, BK):
            k = k_start + rk
            valid_k = k < C
            x = tl.load(
                XN_ptr + m[:, None] * C + k[None, :],
                mask=valid_m[:, None] & valid_k[None, :],
                other=0.0,
            )
            w = tl.load(
                W_ptr + out_ch[:, None] * C + k[None, :],
                mask=valid_d[:, None] & valid_k[None, :],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)

        val = acc.to(OUT_ptr.dtype.element_ty)
        if kind == 0:
            val = (val.to(tl.float32) * inv_sqrt_d).to(OUT_ptr.dtype.element_ty)

        r_loc = m // L
        l_idx = m % L
        dest = OUT_ptr + ((r_loc * H + h) * L + l_idx)[:, None] * D + d[None, :]
        tl.store(dest, val, mask=valid_m[:, None] & valid_d[None, :])

    @triton.jit(do_not_specialize=["r_start", "L", "L_pad", "mask_sr"])
    def _pair_bias_flash_attn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        BIAS_ptr,
        MASK_ptr,
        O_ptr,
        r_start,
        L,
        L_pad,
        mask_sr,
        mask_sl,
        inf_val,
        H: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ROUND_SCORE_BF16: tl.constexpr,
        PRECISION: tl.constexpr,
        ALIGNED_BIAS: tl.constexpr = True,
    ):
        # Grid: (R_cur, cdiv(L, BM), H) so all R_cur rows share the same
        # pair_bias[h, q_tile, :] stripe concurrently in L2 cache.
        r_loc = tl.program_id(0).to(tl.int64)
        q_tile = tl.program_id(1).to(tl.int64)
        h = tl.program_id(2).to(tl.int64)
        rh = r_loc * H + h

        q_pos = q_tile * BM + tl.arange(0, BM)
        valid_q = q_pos < L
        d = tl.arange(0, BD)
        valid_d = d < D

        rh_base = rh * tl.cast(L, tl.int64) * D
        q = tl.load(
            Q_ptr + rh_base + q_pos[:, None] * D + d[None, :],
            mask=valid_q[:, None] & valid_d[None, :],
            other=0.0,
        )

        l_pad_aligned = tl.multiple_of(L_pad, 16) if ALIGNED_BIAS else L_pad
        bias_base = BIAS_ptr + h * tl.cast(L, tl.int64) * tl.cast(
            l_pad_aligned, tl.int64
        )
        if HAS_MASK:
            r_abs = r_start + r_loc
            mask_row_base = MASK_ptr + r_abs * mask_sr

        LOG2E: tl.constexpr = 1.4426950408889634
        m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, BD), dtype=tl.float32)

        k_off = tl.arange(0, BN)
        k_ptrs = K_ptr + rh_base + k_off[:, None].to(tl.int64) * D + d[None, :]
        v_ptrs = V_ptr + rh_base + k_off[:, None].to(tl.int64) * D + d[None, :]
        b_ptrs = bias_base + q_pos[:, None] * l_pad_aligned + k_off[None, :]
        if HAS_MASK:
            m_ptrs = mask_row_base + k_off.to(tl.int64) * mask_sl

        for k_start in range(0, L, BN):
            k_pos = k_start + k_off
            valid_k = k_pos < L
            k = tl.load(k_ptrs, mask=valid_k[:, None] & valid_d[None, :], other=0.0)
            score = tl.dot(q, tl.trans(k), input_precision=PRECISION)
            if ROUND_SCORE_BF16:
                score = score.to(tl.bfloat16).to(tl.float32)

            if HAS_MASK:
                m_val = tl.load(m_ptrs, mask=valid_k, other=0.0)
                m_bias = inf_val * (m_val.to(tl.float32) - 1.0)
                if ROUND_SCORE_BF16:
                    score = (
                        (score + m_bias.to(tl.bfloat16).to(tl.float32)[None, :])
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                else:
                    score = score + m_bias[None, :]

            b = tl.load(b_ptrs, mask=valid_q[:, None] & valid_k[None, :], other=0.0).to(
                tl.float32
            )
            score = score + b
            if ROUND_SCORE_BF16:
                score = score.to(tl.bfloat16).to(tl.float32)

            score = tl.where(valid_k[None, :], score, -float("inf"))

            m_ij = tl.max(score, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            shift = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.math.exp2((m_i - shift) * LOG2E)
            p = tl.math.exp2((score - shift[:, None]) * LOG2E)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v = tl.load(v_ptrs, mask=valid_k[:, None] & valid_d[None, :], other=0.0)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision=PRECISION)
            m_i = m_new

            k_ptrs += BN * D
            v_ptrs += BN * D
            b_ptrs += BN
            if HAS_MASK:
                m_ptrs += BN * mask_sl

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(O_ptr.dtype.element_ty)

        o_ptrs = O_ptr + (r_loc * L + q_pos)[:, None] * (H * D) + (h * D + d)[None, :]
        tl.store(o_ptrs, out, mask=valid_q[:, None] & valid_d[None, :])

    @triton.jit(do_not_specialize=["total"])
    def _fused_gate_inplace_kernel(
        XN_ptr,
        WG_ptr,
        BG_ptr,
        O_ptr,
        total,
        C: tl.constexpr,
        HD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
        valid_m = m < total
        valid_n = n < HD
        rk = tl.arange(0, BK)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, C, BK):
            k = k_start + rk
            valid_k = k < C
            x = tl.load(
                XN_ptr + m[:, None] * C + k[None, :],
                mask=valid_m[:, None] & valid_k[None, :],
                other=0.0,
            )
            w = tl.load(
                WG_ptr + n[:, None] * C + k[None, :],
                mask=valid_n[:, None] & valid_k[None, :],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)

        if HAS_BIAS:
            b = tl.load(BG_ptr + n, mask=valid_n, other=0.0).to(tl.float32)
            acc += b[None, :]
        g_pre = acc.to(O_ptr.dtype.element_ty).to(tl.float32)
        gate = tl.sigmoid(g_pre).to(O_ptr.dtype.element_ty).to(tl.float32)

        o_ptrs = O_ptr + m[:, None] * HD + n[None, :]
        valid = valid_m[:, None] & valid_n[None, :]
        o = tl.load(o_ptrs, mask=valid, other=0.0).to(tl.float32)
        tl.store(o_ptrs, (o * gate).to(O_ptr.dtype.element_ty), mask=valid)

    @triton.jit(do_not_specialize=["r_start", "R_cur", "L", "out_sr", "out_sl"])
    def _out_proj_scatter_kernel(
        O_ptr,
        WO_ptr,
        BO_ptr,
        OUT_ptr,
        r_start,
        R_cur,
        L,
        out_sr,
        out_sl,
        HD: tl.constexpr,
        C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        total = tl.cast(R_cur, tl.int64) * tl.cast(L, tl.int64)
        m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
        valid_m = m < total
        valid_n = n < C
        rk = tl.arange(0, BK)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, HD, BK):
            k = k_start + rk
            valid_k = k < HD
            x = tl.load(
                O_ptr + m[:, None] * HD + k[None, :],
                mask=valid_m[:, None] & valid_k[None, :],
                other=0.0,
            )
            w = tl.load(
                WO_ptr + n[:, None] * HD + k[None, :],
                mask=valid_n[:, None] & valid_k[None, :],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)

        if HAS_BIAS:
            b = tl.load(BO_ptr + n, mask=valid_n, other=0.0).to(tl.float32)
            acc += b[None, :]
        upd = acc.to(O_ptr.dtype.element_ty).to(tl.float32)

        r_loc = m // L
        l_idx = m % L
        r_abs = r_start + r_loc
        dest = OUT_ptr + (r_abs * out_sr + l_idx * out_sl)[:, None] + n[None, :]
        valid = valid_m[:, None] & valid_n[None, :]
        if ADD_RESIDUAL:
            prev = tl.load(dest, mask=valid, other=0.0).to(tl.float32)
            tl.store(dest, prev + upd, mask=valid)
        else:
            tl.store(dest, upd, mask=valid)


def try_pair_biased_msa_attention(
    module,
    m: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    inplace_safe: bool = False,
    round_score_bf16: bool = False,
) -> torch.Tensor | None:
    """Run pair-biased MSAAttention (row or transposed column view) in Triton.

    Handles both contiguous [R, L, C] (ResidueRowAttentionWithPairBias) and
    strided transposed [R, L, C] (PointColumnAttentionWithPairBias where
    m = pz.transpose(-2, -3)) without materializing a transposed copy of m or
    full-tensor QKV/output intermediates.
    """
    if (
        triton is None
        or not m.is_cuda
        or z is None
        or z.device != m.device
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not module.pair_bias
        or module.layer_norm_z is None
        or module.linear_z is None
        or m.ndim != 3
        or z.ndim != 3
        or m.stride(-1) != 1
        or z.stride(-1) != 1
        or m.dtype not in (torch.bfloat16, torch.float32)
        or z.dtype != m.dtype
    ):
        return None

    n_rows, length, c_in = m.shape
    c_z = z.shape[-1]
    mha = module.mha
    n_heads = mha.no_heads
    d_head = mha.c_hidden
    hd = n_heads * d_head

    if (
        n_rows <= 0
        or length <= 0
        or z.shape != (length, length, c_z)
        or c_in != module.c_in
        or c_z != module.c_z
        or c_in > 512
        or c_z > 256
        or d_head > 64
        or n_heads > 32
        or torch.cuda.get_device_capability(m.device)[0] < 8
    ):
        return None

    autocast = torch.is_autocast_enabled("cuda")
    if autocast:
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return None
        dot_dtype = torch.bfloat16
    else:
        dot_dtype = m.dtype

    linears = [
        module.linear_z,
        mha.linear_q,
        mha.linear_k,
        mha.linear_v,
        mha.linear_o,
    ]
    if mha.linear_g is not None:
        linears.append(mha.linear_g)
    if any(getattr(lin, "precision", None) is not None for lin in linears):
        return None
    if any(
        lin.bias is not None
        for lin in (module.linear_z, mha.linear_q, mha.linear_k, mha.linear_v)
    ):
        return None

    valid_param_dtypes = (
        (torch.float32, torch.bfloat16)
        if (autocast or m.dtype == torch.bfloat16)
        else (dot_dtype,)
    )
    all_params = [
        p
        for mod in (module.layer_norm_m, module.layer_norm_z, *linears)
        for p in mod.parameters(recurse=False)
    ]
    if any(
        p.device != m.device
        or not p.is_contiguous()
        or p.dtype not in valid_param_dtypes
        for p in all_params
    ):
        return None

    if mask is not None:
        if (
            mask.ndim != 2
            or mask.shape != (n_rows, length)
            or mask.device != m.device
            or mask.dtype not in (torch.bfloat16, torch.float32, torch.bool)
        ):
            return None

    out_dtype = dot_dtype
    # Check if residual can be safely updated in-place (even when strided transpose view).
    # z is read completely before the chunk loop begins (to project pair_bias), so
    # residual aliasing z (as in TriangleAttention where m is z) is safe.
    can_inplace = (
        residual is not None
        and inplace_safe
        and residual.shape == (n_rows, length, c_in)
        and residual.dtype == out_dtype
        and residual.device == m.device
        and residual.stride(-1) == 1
        and (residual.is_contiguous() or residual.transpose(0, 1).is_contiguous())
        and (not residual.is_inference() or torch.is_inference_mode_enabled())
        and not any(
            torch._C._overlaps(residual, t)
            for t in (*all_params, *((mask,) if mask is not None else ()))
        )
    )
    # Note: residual MAY alias m (that's the exact normal call: pz += attn(pz, z)!).
    # Each chunk reads m[r0:r0+R_cur] before writing residual[r0:r0+R_cur], so
    # aliasing m is safe iff residual has the exact same layout and base as m
    # (or does not overlap m at all).
    if can_inplace and torch._C._overlaps(residual, m):
        can_inplace = (
            residual.data_ptr() == m.data_ptr() and residual.stride() == m.stride()
        )

    output = (
        residual
        if can_inplace
        else torch.empty((n_rows, length, c_in), device=m.device, dtype=out_dtype)
    )

    is_bf16 = dot_dtype == torch.bfloat16
    precision = "ieee"
    props = torch.cuda.get_device_properties(m.device)
    shared_block = props.shared_memory_per_block_optin

    # Pre-cast small linear weights once per call (~0.5 MiB total for 256x256 BF16).
    wz = module.linear_z.weight.to(dot_dtype).contiguous()
    wq = mha.linear_q.weight.to(dot_dtype).contiguous()
    wk = mha.linear_k.weight.to(dot_dtype).contiguous()
    wv = mha.linear_v.weight.to(dot_dtype).contiguous()
    wo = mha.linear_o.weight.to(dot_dtype).contiguous()
    bo = (
        mha.linear_o.bias.to(dot_dtype).contiguous()
        if mha.linear_o.bias is not None
        else wo
    )
    if mha.linear_g is not None:
        wg = mha.linear_g.weight.to(dot_dtype).contiguous()
        bg = (
            mha.linear_g.bias.to(dot_dtype).contiguous()
            if mha.linear_g.bias is not None
            else wg
        )
    else:
        wg = bg = None

    cz_p2 = max(16, triton.next_power_of_2(c_z))
    c_p2 = max(16, triton.next_power_of_2(c_in))
    bh = max(16, triton.next_power_of_2(n_heads))
    bd = max(16, triton.next_power_of_2(d_head))

    # Choose bounded row chunk size so xn + Q + K + V + O <= _CHUNK_SCRATCH_BUDGET_BYTES.
    bytes_per_row = length * (c_in + 4 * hd) * dot_dtype.itemsize
    r_chunk = max(1, min(n_rows, _CHUNK_SCRATCH_BUDGET_BYTES // max(1, bytes_per_row)))
    if r_chunk > 32:
        r_chunk = 32

    # Resource-based tile selection.
    if is_bf16:
        attn_bm = 64 if shared_block >= 49152 else 32
        attn_bn = 64 if shared_block >= 49152 else 32
        attn_nw = 4
        attn_ns = 3 if shared_block >= 65536 else 2
        gemm_bm, gemm_bn, gemm_bk = 64, 64, 64
        gemm_nw, gemm_ns = 4, 2 if shared_block >= 49152 else 1
    else:
        attn_bm, attn_bn, attn_nw, attn_ns = 32, 32, 4, 1
        gemm_bm, gemm_bn, gemm_bk = 32, 32, 32
        gemm_nw, gemm_ns = 4, 1

    inv_sqrt_d = 1.0 / math.sqrt(d_head)
    inf_val = float(min(module.inf, torch.finfo(dot_dtype).max))
    mask_ptr = m if mask is None else mask
    mask_sr = 0 if mask is None else mask.stride(0)
    mask_sl = 0 if mask is None else mask.stride(1)
    l_pad = triton.cdiv(length, 16) * 16

    with torch.cuda.device(m.device):
        # 1. Project pair bias [H, L, L_pad] once and reuse across all row chunks.
        pair_bias = torch.empty(
            (n_heads, length, l_pad), device=m.device, dtype=dot_dtype
        )
        pb_bm = 32 if is_bf16 else 16
        _project_pair_bias_kernel[(triton.cdiv(length * length, pb_bm),)](
            z,
            module.layer_norm_z.weight,
            module.layer_norm_z.bias,
            wz,
            pair_bias,
            length,
            l_pad,
            z.stride(0),
            z.stride(1),
            module.layer_norm_z.eps,
            CZ=c_z,
            CZ_P2=cz_p2,
            H=n_heads,
            BH=bh,
            BM=pb_bm,
            LN_BF16_AFFINE=z.dtype == torch.bfloat16,
            DOT_BF16=is_bf16,
            PRECISION=precision,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )

        # 2. Allocate bounded chunk scratch buffers once and reuse across chunks.
        xn_buf = torch.empty((r_chunk, length, c_in), device=m.device, dtype=dot_dtype)
        q_buf = torch.empty(
            (r_chunk, n_heads, length, d_head), device=m.device, dtype=dot_dtype
        )
        k_buf = torch.empty_like(q_buf)
        v_buf = torch.empty_like(q_buf)
        o_buf = torch.empty((r_chunk, length, hd), device=m.device, dtype=dot_dtype)

        ln_bm = 32 if is_bf16 else 16
        version_bumped = False
        for r0 in range(0, n_rows, r_chunk):
            r_cur = min(r_chunk, n_rows - r0)
            total = r_cur * length

            _ln_pack_kernel[(triton.cdiv(total, ln_bm),)](
                m,
                module.layer_norm_m.weight,
                module.layer_norm_m.bias,
                xn_buf,
                r0,
                r_cur,
                length,
                m.stride(0),
                m.stride(1),
                module.layer_norm_m.eps,
                C=c_in,
                C_P2=c_p2,
                BM=ln_bm,
                LN_BF16_AFFINE=m.dtype == torch.bfloat16,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )

            _qkv_proj_kernel[(triton.cdiv(total, gemm_bm), n_heads, 3)](
                xn_buf,
                wq,
                wk,
                wv,
                q_buf,
                k_buf,
                v_buf,
                r_cur,
                length,
                inv_sqrt_d,
                C=c_in,
                H=n_heads,
                D=d_head,
                BD=bd,
                BM=gemm_bm,
                BK=gemm_bk,
                PRECISION=precision,
                num_warps=gemm_nw,
                num_stages=gemm_ns,
                enable_fp_fusion=False,
            )

            _pair_bias_flash_attn_kernel[
                (r_cur, triton.cdiv(length, attn_bm), n_heads)
            ](
                q_buf,
                k_buf,
                v_buf,
                pair_bias,
                mask_ptr,
                o_buf,
                r0,
                length,
                l_pad,
                mask_sr,
                mask_sl,
                inf_val,
                H=n_heads,
                D=d_head,
                BD=bd,
                BM=attn_bm,
                BN=attn_bn,
                HAS_MASK=mask is not None,
                ROUND_SCORE_BF16=round_score_bf16 and is_bf16,
                PRECISION=precision,
                num_warps=attn_nw,
                num_stages=attn_ns,
                enable_fp_fusion=True,
            )

            if wg is not None:
                _fused_gate_inplace_kernel[
                    (triton.cdiv(total, gemm_bm), triton.cdiv(hd, gemm_bn))
                ](
                    xn_buf,
                    wg,
                    bg,
                    o_buf,
                    total,
                    C=c_in,
                    HD=hd,
                    BM=gemm_bm,
                    BN=gemm_bn,
                    BK=gemm_bk,
                    HAS_BIAS=mha.linear_g.bias is not None,
                    PRECISION=precision,
                    num_warps=gemm_nw,
                    num_stages=gemm_ns,
                    enable_fp_fusion=False,
                )

            if can_inplace and not version_bumped:
                torch.autograd.graph.increment_version(output)
                version_bumped = True

            _out_proj_scatter_kernel[
                (triton.cdiv(total, gemm_bm), triton.cdiv(c_in, gemm_bn))
            ](
                o_buf,
                wo,
                bo,
                output,
                r0,
                r_cur,
                length,
                output.stride(0),
                output.stride(1),
                HD=hd,
                C=c_in,
                BM=gemm_bm,
                BN=gemm_bn,
                BK=gemm_bk,
                HAS_BIAS=mha.linear_o.bias is not None,
                ADD_RESIDUAL=can_inplace,
                PRECISION=precision,
                num_warps=gemm_nw,
                num_stages=gemm_ns,
                enable_fp_fusion=False,
            )

    if residual is None:
        return output
    if can_inplace:
        return output
    return residual.add_(output) if inplace_safe else residual + output


def try_triangle_attention_fused(
    module,
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    inplace_safe: bool = False,
) -> torch.Tensor | None:
    """Run unbatched (or B=1) TriangleAttention end-to-end in Triton.

    Reuses the bounded-workspace pair-bias projection, fused LayerNorm+QKV,
    L2-shared online-softmax FlashAttention, fused gating, and strided
    output/residual kernels for both starting-node and ending-node orientations.
    """
    if (
        triton is None
        or not x.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim not in (3, 4)
        or (x.ndim == 4 and x.shape[0] != 1)
    ):
        return None

    had_batch = x.ndim == 4
    x_3d = x.squeeze(0) if had_batch else x
    res_3d = (
        None if residual is None else (residual.squeeze(0) if had_batch else residual)
    )
    mask_2d = None
    if mask is not None:
        if had_batch:
            if mask.ndim != 3 or mask.shape[0] != 1:
                return None
            mask_2d = mask.squeeze(0)
        else:
            if mask.ndim != 2:
                return None
            mask_2d = mask

    if not module.starting:
        x_3d = x_3d.transpose(-2, -3)
        if res_3d is not None:
            res_3d = res_3d.transpose(-2, -3)
        if mask_2d is not None:
            mask_2d = mask_2d.transpose(-1, -2)

    if x_3d.shape[0] != x_3d.shape[1]:
        return None

    class _TriangleAdapter:
        pair_bias = True
        c_in = module.c_in
        c_z = module.c_in
        inf = module.inf
        layer_norm_m = module.layer_norm
        layer_norm_z = module.layer_norm
        linear_z = module.linear
        mha = module.mha

    out = try_pair_biased_msa_attention(
        _TriangleAdapter(),
        x_3d,
        x_3d,
        mask=mask_2d,
        residual=res_3d,
        inplace_safe=inplace_safe,
        round_score_bf16=True,
    )
    if out is None:
        return None
    if residual is not None and inplace_safe and out.data_ptr() == res_3d.data_ptr():
        return residual
    if not module.starting:
        out = out.transpose(-2, -3)
    return out.unsqueeze(0) if had_batch else out


def try_pair_bias_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor | None:
    """Streaming Triton pair-biased FlashAttention for arbitrary head dim ``D <= 64``.

    Consumes pre-scaled ``q, k, v`` of shape ``[..., H, L, D]`` and contiguous
    ``bias`` of shape ``[..., H, L, L]`` in BF16 without materializing ``[H, L, L]``
    attention logits or probabilities, returning ``[..., L, H, D]``.
    """
    if (
        triton is None
        or not q.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or bias.dtype != q.dtype
        or q.ndim not in (3, 4)
        or k.shape != q.shape
        or v.shape != q.shape
        or bias.ndim != q.ndim
        or not bias.is_contiguous()
        or any(t.device != q.device for t in (k, v, bias))
        or torch.cuda.get_device_capability(q.device)[0] < 8
    ):
        return None
    *batch_dims, h_heads, length, d_head = q.shape
    if (
        length == 0
        or h_heads == 0
        or not (1 <= d_head <= 64)
        or bias.shape != (*batch_dims, h_heads, length, length)
    ):
        return None

    bd = max(16, triton.next_power_of_2(d_head))
    props = torch.cuda.get_device_properties(q.device)
    shared_block = max(
        getattr(props, "shared_memory_per_block_optin", 0),
        props.shared_memory_per_block,
    )
    attn_bm = 64 if shared_block >= 49152 else 32
    attn_bn = 64 if shared_block >= 49152 else 32
    attn_warps = 4
    attn_stages = 3 if shared_block >= 65536 else 2
    aligned_bias = (length % 16) == 0

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    out = torch.empty(
        (*batch_dims, length, h_heads, d_head), device=q.device, dtype=q.dtype
    )

    if q.ndim == 3:
        batches = [(q_c, k_c, v_c, bias, out)]
    else:
        batches = [
            (q_c[b], k_c[b], v_c[b], bias[b], out[b]) for b in range(batch_dims[0])
        ]

    grid = (1, triton.cdiv(length, attn_bm), h_heads)
    with torch.cuda.device(q.device):
        for qb, kb, vb, bb, ob in batches:
            _pair_bias_flash_attn_kernel[grid](
                qb,
                kb,
                vb,
                bb,
                qb,
                ob,
                0,
                length,
                length,
                0,
                0,
                0.0,
                H=h_heads,
                D=d_head,
                BD=bd,
                BM=attn_bm,
                BN=attn_bn,
                HAS_MASK=False,
                ROUND_SCORE_BF16=False,
                PRECISION="ieee",
                ALIGNED_BIAS=aligned_bias,
                num_warps=attn_warps,
                num_stages=attn_stages,
            )
    return out

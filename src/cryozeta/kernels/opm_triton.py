"""Portable SM80+ Triton kernels for OuterProductMean (BF16 and FP32).

Fuses LayerNorm, dual input projections, 2D L2-swizzled contraction, output
projection, normalization, and optional in-place residual accumulation using
bounded scratch buffers. Supports both contiguous [S, N, C_m] and transposed
[N, S, C_m] -> [S, N, C_m] input views without materializing intermediate
copies.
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


# Bounded scratch budgets (shared across tiles).
_B_TILE_BUDGET_BYTES = 160 * 1024**2
_WORKSPACE_BYTES = 128 * 1024**2
_OPM_CHUNKED_WORKSPACE_BYTES = 64 * 1024**2


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "S",
            "S_pad",
            "stride_s",
            "stride_n",
            "n_start",
            "n_count",
            "mask_stride_s",
            "mask_stride_n",
        ]
    )
    def _opm_project_in(
        M_ptr,
        MASK_ptr,
        LN_W_ptr,
        LN_B_ptr,
        W_ptr,
        B_ptr,
        OUT_ptr,
        S,
        S_pad,
        stride_s,
        stride_n,
        n_start,
        n_count,
        mask_stride_s,
        mask_stride_n,
        eps,
        CM: tl.constexpr,
        KP2: tl.constexpr,
        H: tl.constexpr,
        BS: tl.constexpr,
        BH: tl.constexpr,
        OUT_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        FP32_K_TILED: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        s_idx = tl.program_id(0).to(tl.int64) * BS + tl.arange(0, BS)
        local_n = tl.program_id(1).to(tl.int64)
        n_idx = n_start + local_n
        valid_s = s_idx < S
        valid_s_pad = s_idx < S_pad
        k = tl.arange(0, KP2)
        valid_k = k < CM

        dot_dtype: tl.constexpr = OUT_ptr.dtype.element_ty

        # Load m[s_idx, n_idx, 0:CM] and compute nn.LayerNorm in FP32.
        m_ptrs = M_ptr + s_idx[:, None] * stride_s + n_idx * stride_n + k[None, :]
        x = tl.load(m_ptrs, mask=valid_s[:, None] & valid_k[None, :], other=0.0).to(
            tl.float32
        )
        mean = tl.sum(x, axis=1) / CM
        centered = tl.where(valid_k[None, :], x - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / CM
        rstd = tl.rsqrt(var + eps)

        if not FP32_K_TILED:
            ln_w = tl.load(LN_W_ptr + k, mask=valid_k, other=0.0).to(tl.float32)
            ln_b = tl.load(LN_B_ptr + k, mask=valid_k, other=0.0).to(tl.float32)
            xn = tl.where(
                valid_k[None, :],
                centered * rstd[:, None] * ln_w[None, :] + ln_b[None, :],
                0.0,
            ).to(dot_dtype)

        if HAS_MASK:
            m_val = tl.load(
                MASK_ptr + s_idx * mask_stride_s + n_idx * mask_stride_n,
                mask=valid_s,
                other=0.0,
            ).to(tl.float32)

        for h_start in range(0, H, BH):
            h = h_start + tl.arange(0, BH)
            valid_h = h < H
            if FP32_K_TILED:
                acc = tl.zeros((BS, BH), dtype=tl.float32)
                for k_start in range(0, CM, 32):
                    tk = k_start + tl.arange(0, 32)
                    vk = tk < CM
                    xt = tl.load(
                        M_ptr
                        + s_idx[:, None] * stride_s
                        + n_idx * stride_n
                        + tk[None, :],
                        mask=valid_s[:, None] & vk[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    lw = tl.load(LN_W_ptr + tk, mask=vk, other=0.0).to(tl.float32)
                    lb = tl.load(LN_B_ptr + tk, mask=vk, other=0.0).to(tl.float32)
                    xnt = tl.where(
                        vk[None, :],
                        (xt - mean[:, None]) * rstd[:, None] * lw[None, :]
                        + lb[None, :],
                        0.0,
                    ).to(dot_dtype)
                    wt = tl.load(
                        W_ptr + h[:, None].to(tl.int64) * CM + tk[None, :],
                        mask=valid_h[:, None] & vk[None, :],
                        other=0.0,
                    ).to(dot_dtype)
                    acc = tl.dot(xnt, tl.trans(wt), acc, input_precision=PRECISION)
            else:
                w = tl.load(
                    W_ptr + h[:, None].to(tl.int64) * CM + k[None, :],
                    mask=valid_h[:, None] & valid_k[None, :],
                    other=0.0,
                ).to(dot_dtype)
                acc = tl.dot(xn, tl.trans(w), input_precision=PRECISION)

            if HAS_BIAS:
                b = (
                    tl.load(B_ptr + h, mask=valid_h, other=0.0)
                    .to(dot_dtype)
                    .to(tl.float32)
                )
                acc += b[None, :]
            val = acc.to(dot_dtype)
            if HAS_MASK:
                val = (val.to(tl.float32) * m_val[:, None]).to(dot_dtype)
            # Zero out K-padding positions in [S, S_pad) for mask-free contraction.
            val = tl.where(valid_s[:, None], val, 0.0).to(dot_dtype)
            if OUT_TRANSPOSED:
                # A layout: [n_count * H, S_pad]
                out_ptrs = (
                    OUT_ptr
                    + (local_n * H + h[:, None].to(tl.int64)) * S_pad
                    + s_idx[None, :]
                )
                tl.store(
                    out_ptrs,
                    tl.trans(val),
                    mask=valid_h[:, None] & valid_s_pad[None, :],
                )
            else:
                # B layout: [S_pad, n_count * H]
                out_ptrs = (
                    OUT_ptr + (s_idx[:, None] * n_count + local_n) * H + h[None, :]
                )
                tl.store(out_ptrs, val, mask=valid_s_pad[:, None] & valid_h[None, :])

    @triton.jit(do_not_specialize=["CI", "CJ", "S_pad"])
    def _opm_contract_2d(
        A_ptr,
        B_ptr,
        WS_ptr,
        CI,
        CJ,
        S_pad,
        stride_am,
        stride_bk,
        HA: tl.constexpr,
        HB: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        DIRECT_PAIR: tl.constexpr,
        ALIGNED_STRIDES: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        M = CI * HA
        N = CJ * HB
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)

        if ALIGNED_STRIDES:
            s_am = tl.multiple_of(stride_am, 16)
            s_bk = tl.multiple_of(stride_bk, 16)
        else:
            s_am = stride_am
            s_bk = stride_bk

        a_ptrs = A_ptr + rm[:, None].to(tl.int64) * s_am + rk[None, :]
        b_ptrs = B_ptr + rk[:, None].to(tl.int64) * s_bk + rn[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if DIRECT_PAIR:
            for _ in range(0, S_pad, BK):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc = tl.dot(a, b, acc, input_precision=PRECISION)
                a_ptrs += BK
                b_ptrs += tl.cast(BK, tl.int64) * s_bk
            out_val = acc.to(WS_ptr.dtype.element_ty)
            pair_idx = pid_m.to(tl.int64) * CJ + pid_n.to(tl.int64)
            h = tl.arange(0, BM)
            k_ch = tl.arange(0, BN)
            ws_ptrs = WS_ptr + pair_idx * (HA * HB) + h[:, None] * HB + k_ch[None, :]
            tl.store(ws_ptrs, out_val)
        else:
            valid_m = rm < M
            valid_n = rn < N
            for k in range(0, S_pad, BK):
                valid_k = (k + rk) < S_pad
                a = tl.load(a_ptrs, mask=valid_m[:, None] & valid_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=valid_k[:, None] & valid_n[None, :], other=0.0)
                acc = tl.dot(a, b, acc, input_precision=PRECISION)
                a_ptrs += BK
                b_ptrs += tl.cast(BK, tl.int64) * s_bk
            out_val = acc.to(WS_ptr.dtype.element_ty)
            local_i = rm // HA
            h = rm % HA
            local_j = rn // HB
            k_ch = rn % HB
            pair_idx = local_i[:, None].to(tl.int64) * CJ + local_j[None, :].to(
                tl.int64
            )
            ch_idx = h[:, None].to(tl.int64) * HB + k_ch[None, :].to(tl.int64)
            ws_ptrs = WS_ptr + pair_idx * (HA * HB) + ch_idx
            tl.store(ws_ptrs, out_val, mask=valid_m[:, None] & valid_n[None, :])

    @triton.jit(
        do_not_specialize=[
            "i0",
            "j0",
            "CI",
            "CJ",
            "right",
            "norm_si",
            "norm_sj",
        ]
    )
    def _opm_output_project(
        WS_ptr,
        W_ptr,
        B_ptr,
        NORM_ptr,
        OUT_ptr,
        i0,
        j0,
        CI,
        CJ,
        right,
        norm_si,
        norm_sj,
        K: tl.constexpr,
        Z: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SCALAR_NORM: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        pairs = CI * CJ
        local_pair = tl.program_id(0) * BM + tl.arange(0, BM)
        z = tl.program_id(1) * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)

        valid_p = local_pair < pairs
        valid_z = z < Z
        acc = tl.zeros((BM, BN), dtype=tl.float32)

        ws_ptrs = WS_ptr + local_pair[:, None].to(tl.int64) * K + rk[None, :]
        w_ptrs = W_ptr + z[:, None].to(tl.int64) * K + rk[None, :]
        for k in range(0, K, BK):
            valid_k = (k + rk) < K
            x = tl.load(ws_ptrs, mask=valid_p[:, None] & valid_k[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=valid_z[:, None] & valid_k[None, :], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)
            ws_ptrs += BK
            w_ptrs += BK

        if HAS_BIAS:
            acc += tl.load(B_ptr + z, mask=valid_z, other=0.0).to(tl.float32)[None, :]

        # Round to the projection's output dtype before dividing by norm.
        projected = acc.to(OUT_ptr.dtype.element_ty).to(tl.float32)
        out_i = i0 + (local_pair // CJ).to(tl.int64)
        out_j = j0 + (local_pair % CJ).to(tl.int64)
        if SCALAR_NORM:
            norm = tl.load(NORM_ptr).to(tl.float32)
        else:
            norm = tl.load(
                NORM_ptr + out_i * norm_si + out_j * norm_sj,
                mask=valid_p,
                other=1.0,
            ).to(tl.float32)[:, None]

        result = tl.div_rn(projected, norm)
        dest = OUT_ptr + (out_i * right + out_j)[:, None] * Z + z[None, :]
        valid = valid_p[:, None] & valid_z[None, :]
        if ADD_RESIDUAL:
            prev = tl.load(dest, mask=valid, other=0.0).to(tl.float32)
            result = prev + result.to(OUT_ptr.dtype.element_ty).to(tl.float32)
        tl.store(dest, result, mask=valid)

    @triton.jit(do_not_specialize=["first", "sequences", "right"])
    def _opm_contract(
        A,
        B,
        Workspace,
        first,
        sequences,
        right,
        HA: tl.constexpr,
        HB: tl.constexpr,
        TM: tl.constexpr,
        TN: tl.constexpr,
        TK: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        local_pair = tl.program_id(0)
        pair = first + local_pair.to(tl.int64)
        left_row = pair // right
        right_row = pair % right
        h = tl.program_id(1) * TM + tl.arange(0, TM)
        k = tl.program_id(2) * TN + tl.arange(0, TN)
        s_offset = tl.arange(0, TK)
        a_base = A + left_row * sequences * HA
        b_base = B + right_row * sequences * HB
        acc = tl.zeros((TM, TN), dtype=tl.float32)
        for block in range(tl.cdiv(sequences, TK)):
            s = block * TK + s_offset
            a = tl.load(
                a_base + h[:, None] + s[None, :] * HA,
                (h[:, None] < HA) & (s[None, :] < sequences),
                other=0,
            )
            b = tl.load(
                b_base + s[:, None] * HB + k[None, :],
                (s[:, None] < sequences) & (k[None, :] < HB),
                other=0,
            )
            acc = tl.dot(a, b, acc, input_precision=PRECISION)
        offsets = local_pair * (HA * HB) + h[:, None] * HB + k[None, :]
        tl.store(Workspace + offsets, acc, (h[:, None] < HA) & (k[None, :] < HB))

    @triton.jit(do_not_specialize=["first", "count", "right"])
    def _opm_project(
        Workspace,
        Weight,
        Bias,
        Norm,
        Output,
        first,
        count,
        right,
        norm_left_stride,
        norm_right_stride,
        K: tl.constexpr,
        Z: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SCALAR_NORM: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        TM: tl.constexpr,
        TN: tl.constexpr,
        TK: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        local_pair = tl.program_id(0) * TM + tl.arange(0, TM)
        z = tl.program_id(1) * TN + tl.arange(0, TN)
        k_offset = tl.arange(0, TK)
        acc = tl.zeros((TM, TN), dtype=tl.float32)
        for block in range(tl.cdiv(K, TK)):
            k = block * TK + k_offset
            x = tl.load(
                Workspace + local_pair[:, None] * K + k[None, :],
                (local_pair[:, None] < count) & (k[None, :] < K),
                other=0,
            )
            w = tl.load(
                Weight + z[:, None] * K + k[None, :],
                (z[:, None] < Z) & (k[None, :] < K),
                other=0,
            )
            acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)
        if HAS_BIAS:
            acc += tl.load(Bias + z, z < Z, other=0).to(tl.float32)[None, :]
        projected = acc.to(Output.dtype.element_ty).to(tl.float32)
        pair = first + local_pair.to(tl.int64)
        if SCALAR_NORM:
            norm = tl.load(Norm).to(tl.float32)
        else:
            norm_offsets = (
                pair // right * norm_left_stride + pair % right * norm_right_stride
            )
            norm = tl.load(Norm + norm_offsets, local_pair < count, other=1).to(
                tl.float32
            )
            norm = norm[:, None]
        result = tl.div_rn(projected, norm)
        dest = Output + pair[:, None] * Z + z[None, :]
        valid = (local_pair[:, None] < count) & (z[None, :] < Z)
        if ADD_RESIDUAL:
            previous = tl.load(dest, valid, other=0).to(tl.float32)
            result = previous + result.to(Output.dtype.element_ty).to(tl.float32)
        tl.store(dest, result, valid)


def _select_contract_config(device, dot_dtype, ha, hb, precision):
    """Select 2D contraction tile and pipeline parameters from device resources."""
    props = torch.cuda.get_device_properties(device)
    shared_block = props.shared_memory_per_block_optin
    if dot_dtype == torch.bfloat16:
        if ha == 128 and hb == 128:
            # 128x128x64 BF16: (128+128)*64*2*(stages-1) bytes of shared memory.
            if shared_block >= 98304:
                return 128, 128, 64, 8, 4, True
            if shared_block >= 65536:
                return 128, 128, 64, 8, 3, True
            return 64, 64, 32, 4, 3, False
        if shared_block >= 65536:
            return 128, 128, 64, 8, 3, False
        return 64, 64, 32, 4, 3, False
    # FP32 (IEEE or TF32x3)
    if precision == "tf32x3" and shared_block >= 65536:
        return 64, 64, 32, 4, 2, False
    return 32, 32, 32, 4, 2, False


def _select_output_config(device, dot_dtype, z_dim):
    """Select output projection tile parameters from device resources."""
    props = torch.cuda.get_device_properties(device)
    shared_block = props.shared_memory_per_block_optin
    if dot_dtype == torch.bfloat16:
        bn = min(128, max(16, triton.next_power_of_2(z_dim)))
        bk = 64
        # (bm + bn) * bk * 2 * (stages - 1) <= shared_block
        bm = 32
        stages = 3 if (bm + bn) * bk * 2 * 2 <= shared_block else 2
        return bm, bn, bk, 4, stages
    bn = min(64, max(16, triton.next_power_of_2(z_dim)))
    return 32, bn, 32, 4, 2


def try_outer_product_mean(
    m: torch.Tensor,
    layer_norm: torch.nn.LayerNorm,
    linear_1: torch.nn.Linear,
    linear_2: torch.nn.Linear,
    linear_out: torch.nn.Linear,
    eps: float,
    mask: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    use_tf32x3: bool = False,
) -> torch.Tensor | None:
    """Run full OuterProductMean in Triton with bounded tiled workspace.

    Handles both contiguous [S, N, C_m] and transposed/strided [S, N, C_m]
    views (stride(-1) == 1) in BF16 (including CUDA BF16 autocast) and FP32.
    """
    if (
        triton is None
        or not m.is_cuda
        or m.ndim != 3
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or m.stride(-1) != 1
        or m.dtype not in (torch.bfloat16, torch.float32)
        or not isinstance(eps, (float, int))
        or not math.isfinite(eps)
        or eps < 0
    ):
        return None

    sequences, residues, c_m = m.shape
    c_hidden = linear_1.out_features
    c_z = linear_out.out_features
    if (
        sequences <= 0
        or residues <= 0
        or not 0 < c_m <= 512
        or not 0 < c_hidden <= 256
        or not 0 < c_z <= 256
        or linear_1.in_features != c_m
        or linear_2.in_features != c_m
        or linear_2.out_features != c_hidden
        or linear_out.in_features != c_hidden * c_hidden
        or getattr(linear_1, "precision", None) is not None
        or getattr(linear_2, "precision", None) is not None
        or getattr(linear_out, "precision", None) is not None
        or not isinstance(layer_norm, torch.nn.LayerNorm)
        or layer_norm.normalized_shape != (c_m,)
        or layer_norm.weight is None
        or layer_norm.bias is None
    ):
        return None

    if torch.cuda.get_device_capability(m.device)[0] < 8:
        return None

    autocast = torch.is_autocast_enabled("cuda")
    if autocast:
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return None
        dot_dtype = torch.bfloat16
    else:
        dot_dtype = m.dtype

    # Verify parameter devices, contiguity, and dtypes.
    ln_params = (layer_norm.weight, layer_norm.bias)
    lin_params = [
        p
        for layer in (linear_1, linear_2, linear_out)
        for p in (layer.weight, layer.bias)
        if p is not None
    ]
    valid_lin_dtypes = (
        (torch.float32, torch.bfloat16)
        if (autocast or m.dtype == torch.bfloat16)
        else (dot_dtype,)
    )
    valid_ln_dtypes = (torch.float32, m.dtype)
    if any(
        p.device != m.device or not p.is_contiguous() or p.dtype not in valid_ln_dtypes
        for p in ln_params
    ) or any(
        p.device != m.device or not p.is_contiguous() or p.dtype not in valid_lin_dtypes
        for p in lin_params
    ):
        return None

    if mask is not None:
        if (
            mask.ndim != 2
            or mask.shape != (sequences, residues)
            or mask.device != m.device
            or mask.dtype not in (torch.bfloat16, torch.float32, torch.bool)
        ):
            return None

    out_dtype = dot_dtype
    if mask is None:
        # Match OpenFold's scalar norm: (m.new_full((), S) + eps) in out_dtype.
        # For BF16, S > 4096 overflows exact BF16 representation, so only use
        # scalar norm when mask is None and (out_dtype != bfloat16 or S <= 4096).
        if out_dtype == torch.bfloat16 and sequences > 4096:
            # Compute mask-ones norm to match reference precision for S > 4096.
            norm_val = m.new_full((), sequences, dtype=out_dtype) + eps
        else:
            norm_val = m.new_full((), sequences, dtype=out_dtype) + eps
        scalar_norm = True
        norm_strides = (0, 0)
    else:
        mask_f = mask.to(out_dtype)
        norm_val = torch.einsum("ab,ad->bd", mask_f, mask_f) + eps
        scalar_norm = False
        norm_strides = norm_val.stride()

    all_inputs = [m, *ln_params, *lin_params]
    if mask is not None:
        all_inputs.append(mask)
    if not scalar_norm:
        all_inputs.append(norm_val)

    write_inplace = residual is not None and (
        residual.shape == (residues, residues, c_z)
        and residual.dtype == out_dtype
        and residual.device == m.device
        and residual.is_contiguous()
        and (not residual.is_inference() or torch.is_inference_mode_enabled())
        and not any(torch._C._overlaps(residual, t) for t in all_inputs)
    )
    output = (
        residual
        if write_inplace
        else torch.empty((residues, residues, c_z), device=m.device, dtype=out_dtype)
    )

    precision = "tf32x3" if dot_dtype == torch.float32 and use_tf32x3 else "ieee"
    c_bm, c_bn, c_bk, c_nw, c_ns, direct_pair = _select_contract_config(
        m.device, dot_dtype, c_hidden, c_hidden, precision
    )
    o_bm, o_bn, o_bk, o_nw, o_ns = _select_output_config(m.device, dot_dtype, c_z)

    # Pad S to multiple of c_bk so contraction loads are aligned and mask-free.
    s_pad = triton.cdiv(sequences, c_bk) * c_bk
    elem_bytes = dot_dtype.itemsize

    # Budget B_tile ([s_pad, cj_proj * c_hidden]), A_tile ([ci * c_hidden, s_pad]),
    # and Workspace ([ci * cj_ws, c_hidden * c_hidden]).
    ws_pair_bytes = c_hidden * c_hidden * elem_bytes
    max_ws_pairs = max(1, _WORKSPACE_BYTES // ws_pair_bytes)

    ci = min(residues, 64)
    cj_ws = min(residues, max(1, max_ws_pairs // ci))
    if cj_ws >= 64:
        cj_ws = min(residues, 64)

    # Keep B_tile contiguous per cj_ws sub-tile: [n_sub, s_pad, cj_ws * c_hidden]
    # or single [s_pad, cj_proj * c_hidden] with aligned stride.
    col_bytes = s_pad * c_hidden * elem_bytes
    cj_proj = min(residues, max(cj_ws, _B_TILE_BUDGET_BYTES // max(1, col_bytes)))
    if cj_proj > cj_ws:
        cj_proj = (cj_proj // cj_ws) * cj_ws
    cj_proj = max(1, min(residues, cj_proj))
    cj_ws = min(cj_ws, cj_proj)

    # Prepare cast weights once (tiny: <= 4 MiB for 128x16384 BF16).
    w1 = linear_1.weight.to(dot_dtype).contiguous()
    b1 = linear_1.bias.to(dot_dtype).contiguous() if linear_1.bias is not None else w1
    w2 = linear_2.weight.to(dot_dtype).contiguous()
    b2 = linear_2.bias.to(dot_dtype).contiguous() if linear_2.bias is not None else w2
    wo = linear_out.weight.to(dot_dtype).contiguous()
    bo = (
        linear_out.bias.to(dot_dtype).contiguous()
        if linear_out.bias is not None
        else wo
    )
    ln_w = layer_norm.weight.contiguous()
    ln_b = layer_norm.bias.contiguous()

    kp2 = max(32 if dot_dtype == torch.bfloat16 else 16, triton.next_power_of_2(c_m))
    fp32_k_tiled = dot_dtype == torch.float32 and kp2 > 128
    in_bs = 64 if dot_dtype == torch.bfloat16 else 32
    in_bh = min(64, max(16, triton.next_power_of_2(c_hidden)))
    if dot_dtype == torch.float32:
        in_bh = min(32, in_bh)

    mask_ptr = m if mask is None else mask
    mask_s_stride = 0 if mask is None else mask.stride(0)
    mask_n_stride = 0 if mask is None else mask.stride(1)

    with torch.cuda.device(m.device):
        a_buf = torch.empty((ci * c_hidden, s_pad), device=m.device, dtype=dot_dtype)
        b_buf = torch.empty(
            (s_pad, cj_proj * c_hidden), device=m.device, dtype=dot_dtype
        )
        ws_buf = torch.empty(
            (ci * cj_ws, c_hidden * c_hidden), device=m.device, dtype=dot_dtype
        )
        version_incremented = False

        for j0 in range(0, residues, cj_proj):
            cj_p = min(cj_proj, residues - j0)
            b_view = b_buf.view(-1)[: s_pad * cj_p * c_hidden].view(
                s_pad, cj_p * c_hidden
            )
            _opm_project_in[(triton.cdiv(s_pad, in_bs), cj_p)](
                m,
                mask_ptr,
                ln_w,
                ln_b,
                w2,
                b2,
                b_view,
                sequences,
                s_pad,
                m.stride(0),
                m.stride(1),
                j0,
                cj_p,
                mask_s_stride,
                mask_n_stride,
                layer_norm.eps,
                CM=c_m,
                KP2=kp2,
                H=c_hidden,
                BS=in_bs,
                BH=in_bh,
                OUT_TRANSPOSED=False,
                HAS_BIAS=linear_2.bias is not None,
                HAS_MASK=mask is not None,
                FP32_K_TILED=fp32_k_tiled,
                PRECISION=precision,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
            b_stride_k = b_view.stride(0)
            aligned_strides = (s_pad % 16 == 0) and (b_stride_k % 16 == 0)
            for i0 in range(0, residues, ci):
                ci_cur = min(ci, residues - i0)
                a_view = a_buf[: ci_cur * c_hidden, :]
                _opm_project_in[(triton.cdiv(s_pad, in_bs), ci_cur)](
                    m,
                    mask_ptr,
                    ln_w,
                    ln_b,
                    w1,
                    b1,
                    a_view,
                    sequences,
                    s_pad,
                    m.stride(0),
                    m.stride(1),
                    i0,
                    ci_cur,
                    mask_s_stride,
                    mask_n_stride,
                    layer_norm.eps,
                    CM=c_m,
                    KP2=kp2,
                    H=c_hidden,
                    BS=in_bs,
                    BH=in_bh,
                    OUT_TRANSPOSED=True,
                    HAS_BIAS=linear_1.bias is not None,
                    HAS_MASK=mask is not None,
                    FP32_K_TILED=fp32_k_tiled,
                    PRECISION=precision,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                for dj in range(0, cj_p, cj_ws):
                    cj_cur = min(cj_ws, cj_p - dj)
                    b_sub = b_view[:, dj * c_hidden : (dj + cj_cur) * c_hidden]
                    aligned_strides = (
                        (s_pad % 16 == 0)
                        and (b_stride_k % 16 == 0)
                        and (b_sub.data_ptr() % 16 == 0)
                    )
                    grid_c = (
                        triton.cdiv(ci_cur * c_hidden, c_bm)
                        * triton.cdiv(cj_cur * c_hidden, c_bn),
                    )
                    _opm_contract_2d[grid_c](
                        a_view,
                        b_sub,
                        ws_buf,
                        ci_cur,
                        cj_cur,
                        s_pad,
                        a_view.stride(0),
                        b_stride_k,
                        HA=c_hidden,
                        HB=c_hidden,
                        BM=c_bm,
                        BN=c_bn,
                        BK=c_bk,
                        GROUP_M=8,
                        DIRECT_PAIR=direct_pair,
                        ALIGNED_STRIDES=aligned_strides,
                        PRECISION=precision,
                        num_warps=c_nw,
                        num_stages=c_ns,
                    )
                    if write_inplace and not version_incremented:
                        torch.autograd.graph.increment_version(output)
                        version_incremented = True
                    grid_o = (
                        triton.cdiv(ci_cur * cj_cur, o_bm),
                        triton.cdiv(c_z, o_bn),
                    )
                    _opm_output_project[grid_o](
                        ws_buf,
                        wo,
                        bo,
                        norm_val,
                        output,
                        i0,
                        j0 + dj,
                        ci_cur,
                        cj_cur,
                        residues,
                        *norm_strides,
                        K=c_hidden * c_hidden,
                        Z=c_z,
                        HAS_BIAS=linear_out.bias is not None,
                        SCALAR_NORM=scalar_norm,
                        ADD_RESIDUAL=write_inplace,
                        BM=o_bm,
                        BN=o_bn,
                        BK=o_bk,
                        PRECISION=precision,
                        num_warps=o_nw,
                        num_stages=o_ns,
                        enable_fp_fusion=False,
                    )
    if residual is not None and not write_inplace:
        return residual.add_(output)
    return output


def try_triton_opm(
    a, b, weight, bias, norm, chunk_size, *, use_tf32x3=False, residual=None
):
    """Run the inference kernel for contiguous, unbatched BF16 or FP32 on SM80+."""
    if (
        triton is None
        or not a.is_cuda
        or a.ndim != 3
        or b.ndim != 3
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not a.is_contiguous()
        or not b.is_contiguous()
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None

    left, sequences, ha = a.shape
    right, b_sequences, hb = b.shape
    if weight.ndim != 2 or weight.shape[1] != ha * hb:
        return None
    z = weight.shape[0]
    norm_left, norm_right = (1, 1, *norm.shape)[-2:]
    if (
        sequences != b_sequences
        or not 0 < sequences < 2**31 // max(ha, hb, 1)
        or min(left, right, ha, hb, z, chunk_size) <= 0
        or max(ha, hb, z) > 256
        or (bias is not None and bias.shape != (z,))
        or norm.dtype != a.dtype
        or norm.ndim > 2
        or norm_left not in (1, left)
        or norm_right not in (1, right)
    ):
        return None

    autocast = torch.is_autocast_enabled("cuda")
    if autocast and (
        a.dtype != torch.bfloat16 or torch.get_autocast_dtype("cuda") != a.dtype
    ):
        return None
    valid_dtypes = (torch.float32, a.dtype) if autocast else (a.dtype,)
    parameters = (weight,) if bias is None else (weight, bias)
    if (
        any(
            param.dtype not in valid_dtypes
            or param.device != a.device
            or not param.is_contiguous()
            for param in parameters
        )
        or b.device != a.device
        or norm.device != a.device
    ):
        return None
    if torch.cuda.get_device_capability(a.device)[0] < 8:
        return None

    write_inplace = residual is not None and (
        residual.shape == (left, right, z)
        and residual.dtype == a.dtype
        and residual.device == a.device
        and residual.is_contiguous()
        and (not residual.is_inference() or torch.is_inference_mode_enabled())
        and not any(
            torch._C._overlaps(residual, value) for value in (a, b, norm, *parameters)
        )
    )
    output = residual if write_inplace else a.new_empty((left, right, z))
    pairs = left * right
    capacity = min(
        pairs,
        chunk_size * right,
        _OPM_CHUNKED_WORKSPACE_BYTES // (a.element_size() * ha * hb),
    )
    workspace = a.new_empty((capacity, ha * hb))
    weight_cast = weight.to(a.dtype)
    bias_cast = bias.to(a.dtype) if bias is not None else weight_cast
    scalar_norm = norm.ndim == 0
    norm_strides = (0, 0) if scalar_norm else norm.expand(left, right).stride()

    precision = "tf32x3" if a.dtype == torch.float32 and use_tf32x3 else "ieee"
    contract_tile = 32 if a.dtype == torch.float32 and precision == "ieee" else 128
    contract_m = min(contract_tile, max(16, triton.next_power_of_2(ha)))
    contract_n = min(contract_tile, max(16, triton.next_power_of_2(hb)))
    project_m = 32
    project_n = min(64, max(16, triton.next_power_of_2(z)))
    with torch.cuda.device(a.device):
        for first in range(0, pairs, capacity):
            count = min(pairs - first, capacity)
            _opm_contract[
                (count, triton.cdiv(ha, contract_m), triton.cdiv(hb, contract_n))
            ](
                a,
                b,
                workspace,
                first,
                sequences,
                right,
                ha,
                hb,
                contract_m,
                contract_n,
                32,
                precision,
                enable_fp_fusion=False,
            )
            if write_inplace and first == 0:
                torch.autograd.graph.increment_version(output)
            _opm_project[(triton.cdiv(count, project_m), triton.cdiv(z, project_n))](
                workspace,
                weight_cast,
                bias_cast,
                norm,
                output,
                first,
                count,
                right,
                *norm_strides,
                ha * hb,
                z,
                bias is not None,
                scalar_norm,
                write_inplace,
                project_m,
                project_n,
                64,
                precision,
                enable_fp_fusion=False,
            )
    if residual is not None and not write_inplace:
        return residual.add_(output)
    return output

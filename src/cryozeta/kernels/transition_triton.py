"""CUDA inference kernels for the gated Transition in AF3 Algorithm 11."""

import logging
import math

import torch

try:
    import triton
    import triton.language as tl
    from triton.errors import TritonError
except ImportError:  # pragma: no cover - triton ships with CUDA torch builds
    triton = None
    tl = None

    class TritonError(Exception):
        pass


_logger = logging.getLogger(__name__)
_failed_configs = set()
_MAX_GATE_BYTES = 32 * 1024**2

if triton is not None:

    @triton.jit
    def _transition_load(x_ptr, m, k, valid_m, CIN: tl.constexpr):
        return tl.load(
            x_ptr + m[:, None] * CIN + k[None, :],
            valid_m[:, None] & (k[None, :] < CIN),
            other=0.0,
        ).to(tl.float32)

    @triton.jit
    def _transition_stats(x, k, eps, CIN: tl.constexpr, LEGACY_RSTD: tl.constexpr):
        mean = tl.sum(x, axis=1) / CIN
        centered = tl.where(k[None, :] < CIN, x - mean[:, None], 0.0)
        var = tl.sum(centered * centered, axis=1) / CIN
        if LEGACY_RSTD:
            rstd = 1.0 / tl.sqrt(var + eps)
        else:
            rstd = tl.rsqrt(var + eps)
        return centered, mean, rstd

    @triton.jit
    def _transition_affine(
        centered, rstd, ln_w_ptr, ln_b_ptr, k, CIN: tl.constexpr, X_DTYPE: tl.constexpr
    ):
        # OpenFold LayerNorm uses the activation dtype for its affine parameters.
        weight = tl.load(ln_w_ptr + k, k < CIN, other=0.0).to(X_DTYPE).to(tl.float32)
        bias = tl.load(ln_b_ptr + k, k < CIN, other=0.0).to(X_DTYPE).to(tl.float32)
        y = centered * rstd[:, None] * weight[None, :] + bias[None, :]
        return tl.where(k[None, :] < CIN, y, 0.0).to(X_DTYPE)

    @triton.jit
    def _transition_normalize(
        x_ptr,
        ln_w_ptr,
        ln_b_ptr,
        m,
        k,
        valid_m,
        eps,
        CIN: tl.constexpr,
        LEGACY_RSTD: tl.constexpr = False,
    ):
        x = _transition_load(x_ptr, m, k, valid_m, CIN)
        centered, _, rstd = _transition_stats(x, k, eps, CIN, LEGACY_RSTD)
        return _transition_affine(
            centered, rstd, ln_w_ptr, ln_b_ptr, k, CIN, x_ptr.dtype.element_ty
        )

    @triton.jit
    def _transition_up_tile(
        xn,
        weight_ptr,
        n,
        k,
        CIN: tl.constexpr,
        H: tl.constexpr,
        DOT_DTYPE: tl.constexpr,
        acc=None,
    ):
        offsets = n[:, None] * CIN + k[None, :]
        mask = (n[:, None] < H) & (k[None, :] < CIN)
        weight = tl.load(weight_ptr + offsets, mask, other=0.0).to(DOT_DTYPE)
        return tl.dot(xn, tl.trans(weight), acc, input_precision="tf32x3")

    @triton.jit
    def _transition_gate(a, b, DOT_DTYPE: tl.constexpr):
        # The PyTorch BF16 linears, SiLU and multiply each round their output.
        a_fp32 = a.to(DOT_DTYPE).to(tl.float32)
        b_fp32 = b.to(DOT_DTYPE).to(tl.float32)
        silu = (a_fp32 * tl.sigmoid(a_fp32)).to(DOT_DTYPE)
        return (silu.to(tl.float32) * b_fp32).to(DOT_DTYPE)

    @triton.jit(do_not_specialize=["rows", "row_start"])
    def _transition_gate_kernel(
        x_ptr,
        ln_w_ptr,
        ln_b_ptr,
        wa_ptr,
        wb_ptr,
        gate_ptr,
        rows,
        row_start,
        eps,
        CIN: tl.constexpr,
        KP2: tl.constexpr,
        H: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        PRE_NORMALIZED: tl.constexpr = False,
    ):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, KP2)
        # The input row offset can exceed 2**31 elements for large pair tensors.
        absolute_m = row_start + m.to(tl.int64)
        dot_dtype: tl.constexpr = gate_ptr.dtype.element_ty
        if PRE_NORMALIZED:
            xn = _transition_load(x_ptr, absolute_m, k, m < rows, CIN).to(dot_dtype)
            a = _transition_up_tile(xn, wa_ptr, n, k, CIN, H, dot_dtype)
            b = _transition_up_tile(xn, wb_ptr, n, k, CIN, H, dot_dtype)
        elif dot_dtype == tl.float32 and KP2 > 128:
            # Keep only the row statistics across the K loop to avoid spilling
            # wide TF32x3 operands. Each normalized slice feeds both projections.
            x = _transition_load(x_ptr, absolute_m, k, m < rows, CIN)
            _, mean, rstd = _transition_stats(x, k, eps, CIN, False)
            a = tl.zeros((BM, BN), dtype=tl.float32)
            b = tl.zeros((BM, BN), dtype=tl.float32)
            for k_start in range(0, CIN, 32):
                tile_k = k_start + tl.arange(0, 32)
                x_tile = _transition_load(x_ptr, absolute_m, tile_k, m < rows, CIN)
                xn = _transition_affine(
                    x_tile - mean[:, None],
                    rstd,
                    ln_w_ptr,
                    ln_b_ptr,
                    tile_k,
                    CIN,
                    dot_dtype,
                )
                a = _transition_up_tile(xn, wa_ptr, n, tile_k, CIN, H, dot_dtype, a)
                b = _transition_up_tile(xn, wb_ptr, n, tile_k, CIN, H, dot_dtype, b)
        else:
            xn = _transition_normalize(
                x_ptr, ln_w_ptr, ln_b_ptr, absolute_m, k, m < rows, eps, CIN
            ).to(dot_dtype)
            a = _transition_up_tile(xn, wa_ptr, n, k, CIN, H, dot_dtype)
            b = _transition_up_tile(xn, wb_ptr, n, k, CIN, H, dot_dtype)
        g = _transition_gate(a, b, dot_dtype)
        tl.store(
            gate_ptr + m[:, None] * H + n[None, :],
            g,
            (m[:, None] < rows) & (n[None, :] < H),
        )

    @triton.jit(do_not_specialize=["rows", "row_start"])
    def _relu_transition_up_kernel(
        x_ptr,
        ln_w_ptr,
        ln_b_ptr,
        weight_ptr,
        bias_ptr,
        hidden_ptr,
        rows,
        row_start,
        eps,
        CIN: tl.constexpr,
        KP2: tl.constexpr,
        H: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, KP2)
        absolute_m = row_start + m.to(tl.int64)
        dot_dtype: tl.constexpr = hidden_ptr.dtype.element_ty
        if dot_dtype == tl.float32 and KP2 > 128:
            x = _transition_load(x_ptr, absolute_m, k, m < rows, CIN)
            _, mean, rstd = _transition_stats(x, k, eps, CIN, False)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k_start in range(0, CIN, 32):
                tile_k = k_start + tl.arange(0, 32)
                x_tile = _transition_load(x_ptr, absolute_m, tile_k, m < rows, CIN)
                xn = _transition_affine(
                    x_tile - mean[:, None],
                    rstd,
                    ln_w_ptr,
                    ln_b_ptr,
                    tile_k,
                    CIN,
                    x_ptr.dtype.element_ty,
                ).to(dot_dtype)
                acc = _transition_up_tile(
                    xn, weight_ptr, n, tile_k, CIN, H, dot_dtype, acc
                )
        else:
            xn = _transition_normalize(
                x_ptr, ln_w_ptr, ln_b_ptr, absolute_m, k, m < rows, eps, CIN
            ).to(dot_dtype)
            acc = _transition_up_tile(xn, weight_ptr, n, k, CIN, H, dot_dtype)
        bias = tl.load(bias_ptr + n, n < H, other=0).to(dot_dtype).to(tl.float32)
        projected = (acc + bias[None, :]).to(dot_dtype)
        # A comparison preserves NaNs and signed zeros as in torch.relu.
        hidden = tl.where(projected < 0, 0, projected)
        tl.store(
            hidden_ptr + m[:, None] * H + n[None, :],
            hidden,
            (m[:, None] < rows) & (n[None, :] < H),
        )

    @triton.jit(do_not_specialize=["rows", "row_start"])
    def _transition_down_kernel(
        gate_ptr,
        wo_ptr,
        out_ptr,
        rows,
        row_start,
        CIN: tl.constexpr,
        H: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        bias_ptr=None,
        mask_ptr=None,
    ):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        dot_dtype: tl.constexpr = gate_ptr.dtype.element_ty
        for k_start in range(0, H, BK):
            h = k_start + k
            g = tl.load(
                gate_ptr + m[:, None] * H + h[None, :],
                (m[:, None] < rows) & (h[None, :] < H),
                other=0.0,
            )
            wo = tl.load(
                wo_ptr + n[:, None] * H + h[None, :],
                (n[:, None] < CIN) & (h[None, :] < H),
                other=0.0,
            ).to(dot_dtype)
            acc = tl.dot(g, tl.trans(wo), acc, input_precision="tf32x3")
        out_rows = row_start + m.to(tl.int64)
        destination = out_ptr + out_rows[:, None] * CIN + n[None, :]
        valid = (m[:, None] < rows) & (n[None, :] < CIN)
        if bias_ptr is not None:
            bias = tl.load(bias_ptr + n, n < CIN, other=0).to(dot_dtype).to(tl.float32)
            acc += bias[None, :]
        result = acc.to(dot_dtype)
        if mask_ptr is not None:
            mask = tl.load(mask_ptr + out_rows, m < rows, other=0).to(tl.float32)
            result = result.to(tl.float32) * mask[:, None]
            if mask_ptr.dtype.element_ty != tl.float32:
                result = result.to(dot_dtype)
        if ADD_RESIDUAL:
            result = tl.load(destination, valid, other=0.0).to(tl.float32) + result.to(
                tl.float32
            )
        tl.store(destination, result, valid)

    @triton.jit(do_not_specialize=["rows"])
    def _fused_transition_kernel(
        x_ptr,
        ln_w_ptr,
        ln_b_ptr,
        wa_ptr,
        wb_ptr,
        wo_ptr,
        out_ptr,
        rows,
        eps,
        CIN: tl.constexpr,
        KP2: tl.constexpr,
        H: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        # Confidence's original single-CTA path consumes each gate tile in registers.
        m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        k = tl.arange(0, KP2)
        xn = _transition_normalize(
            x_ptr, ln_w_ptr, ln_b_ptr, m, k, m < rows, eps, CIN, LEGACY_RSTD=True
        )
        acc = tl.zeros((BM, KP2), dtype=tl.float32)
        for n_start in range(0, H, BN):
            n = n_start + tl.arange(0, BN)
            a = _transition_up_tile(xn, wa_ptr, n, k, CIN, H, tl.float32)
            b = _transition_up_tile(xn, wb_ptr, n, k, CIN, H, tl.float32)
            g = _transition_gate(a, b, tl.float32)
            wo = tl.load(
                wo_ptr + k[:, None] * H + n[None, :],
                (k[:, None] < CIN) & (n[None, :] < H),
                other=0.0,
            )
            acc = tl.dot(g, tl.trans(wo), acc, input_precision="tf32x3")
        tl.store(
            out_ptr + m[:, None] * CIN + k[None, :],
            acc,
            (m[:, None] < rows) & (k[None, :] < CIN),
        )


def try_fused_transition(
    x: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wo: torch.Tensor,
    eps: float,
    *,
    chunk_budget_bytes: int | None = None,
    add_residual_inplace: bool = False,
    use_hybrid_bf16: bool = False,
) -> torch.Tensor | None:
    """Run an eager CUDA Transition or decline unsupported calls.

    A positive budget enables the tiled pair of kernels. Only the gated hidden
    values for one row chunk are written to scratch. Scratch is bounded by the
    budget and 32 MiB, with a minimum of one row. Each weight tile is cast on
    load as needed.
    The optional confidence route uses single-kernel FP32 fusion without scratch.
    The chunked route can add its output to a private input buffer in place.
    The experimental BF16 route uses PyTorch LayerNorm and output GEMM around
    the Triton gated projection.
    """
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"LayerNorm eps must be finite and >= 0, got {eps}")
    if (
        triton is None
        or not x.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.dim() != 2
        or x.dtype not in (torch.float32, torch.bfloat16)
        or not x.is_contiguous()
    ):
        return None
    rows, c_in = x.shape
    if (
        rows == 0
        or not 0 < c_in <= 384
        or ln_weight.shape != (c_in,)
        or ln_bias.shape != (c_in,)
        or wa.dim() != 2
        or not 0 < wa.shape[0] <= 1536
        or wa.shape[1] != c_in
        or wb.shape != wa.shape
        or wo.shape != (c_in, wa.shape[0])
    ):
        return None
    h = wa.shape[0]
    dot_dtype = x.dtype
    autocast = torch.is_autocast_enabled("cuda")
    if autocast:
        dot_dtype = torch.get_autocast_dtype("cuda")
        if dot_dtype != torch.bfloat16:
            return None
    projection_dtypes = (torch.float32, torch.bfloat16) if autocast else (dot_dtype,)
    norm_dtypes = (torch.float32, x.dtype)
    if (
        any(weight.dtype not in projection_dtypes for weight in (wa, wb, wo))
        or any(weight.dtype not in norm_dtypes for weight in (ln_weight, ln_bias))
        or any(
            weight.device != x.device or not weight.is_contiguous()
            for weight in (ln_weight, ln_bias, wa, wb, wo)
        )
    ):
        return None
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        return None
    chunked = chunk_budget_bytes is not None
    if chunked:
        if chunk_budget_bytes <= 0:
            return None
    elif c_in > 256 or x.dtype != torch.float32 or autocast or add_residual_inplace:
        return None

    if use_hybrid_bf16 and (
        not chunked or x.dtype != torch.bfloat16 or add_residual_inplace
    ):
        return None

    config_key = (
        x.device.index,
        c_in,
        h,
        x.dtype,
        dot_dtype,
        chunked,
        add_residual_inplace,
        use_hybrid_bf16,
    )
    if config_key in _failed_configs:
        return None
    if add_residual_inplace and (
        (x.is_inference() and not torch.is_inference_mode_enabled())
        or any(torch._C._overlaps(x, t) for t in (ln_weight, ln_bias, wa, wb, wo))
    ):
        return None
    output = x if add_residual_inplace else torch.empty_like(x)
    kp2 = max(32 if dot_dtype == torch.bfloat16 else 16, triton.next_power_of_2(c_in))
    try:
        with torch.cuda.device(x.device):
            if chunked:
                _chunked_transition(
                    x,
                    ln_weight,
                    ln_bias,
                    wa,
                    wb,
                    wo,
                    output,
                    eps,
                    kp2,
                    dot_dtype,
                    chunk_budget_bytes,
                    add_residual_inplace,
                    use_hybrid_bf16,
                )
            else:
                _fused_transition_kernel[(triton.cdiv(rows, 16),)](
                    x,
                    ln_weight,
                    ln_bias,
                    wa,
                    wb,
                    wo,
                    output,
                    rows,
                    eps,
                    CIN=c_in,
                    KP2=kp2,
                    H=h,
                    BM=16,
                    BN=32,
                    num_stages=1,
                )
    except (TritonError, FileNotFoundError, RuntimeError) as exc:
        # An earlier chunk may already have written to the input buffer.
        if add_residual_inplace or (
            isinstance(exc, RuntimeError) and "ptxas" not in str(exc).lower()
        ):
            raise
        _failed_configs.add(config_key)
        _logger.warning(
            "Triton Transition unavailable for CIN=%d H=%d %s on %s: %s",
            c_in,
            h,
            dot_dtype,
            x.device,
            exc,
        )
        return None
    if add_residual_inplace:
        torch.autograd.graph.increment_version(x)
    return output


def _run_relu_transition(
    x: torch.Tensor,
    output: torch.Tensor,
    mask: torch.Tensor | None,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    up_weight: torch.Tensor,
    up_bias: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor,
    eps: float,
    *,
    add_residual: bool,
    chunk_budget_bytes: int = _MAX_GATE_BYTES,
) -> bool:
    """Run the biased ReLU Transition using at most one chunk of hidden rows."""
    if (
        triton is None
        or not x.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim < 2
        or not x.is_contiguous()
        or (add_residual and x.is_inference() and not torch.is_inference_mode_enabled())
        or x.dtype not in (torch.float32, torch.bfloat16)
        or not math.isfinite(eps)
        or eps < 0
        or up_weight.ndim != 2
    ):
        return False

    c_in = x.shape[-1]
    h = up_weight.shape[0]
    if not 0 < c_in <= 384 or not 0 < h <= 1536 or not x.numel():
        return False
    params = (ln_weight, ln_bias, up_weight, up_bias, down_weight, down_bias)
    shapes = ((c_in,), (c_in,), (h, c_in), (h,), (c_in, h), (c_in,))
    if any(
        tensor is None
        or tensor.shape != shape
        or tensor.device != x.device
        or not tensor.is_contiguous()
        or tensor.dtype not in (torch.bfloat16, torch.float32)
        or (add_residual and torch._C._overlaps(output, tensor))
        for tensor, shape in zip(params, shapes, strict=True)
    ):
        return False
    if mask is not None and (
        mask.shape != x.shape[:-1]
        or mask.device != x.device
        or not mask.is_contiguous()
        or mask.dtype not in (torch.bool, torch.bfloat16, torch.float32)
        or (add_residual and torch._C._overlaps(output, mask))
    ):
        return False

    if x.dtype == torch.float32 and any(
        t.dtype != x.dtype for t in (ln_weight, ln_bias)
    ):
        return False

    dot_dtype = x.dtype
    if torch.is_autocast_enabled("cuda"):
        if torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return False
        dot_dtype = torch.bfloat16
    elif x.dtype == torch.float32 and any(t.dtype != x.dtype for t in params[2:]):
        return False

    row_bytes = h * dot_dtype.itemsize
    max_rows = min(chunk_budget_bytes, _MAX_GATE_BYTES) // row_bytes
    if max_rows < 1 or torch.cuda.get_device_capability(x.device)[0] < 8:
        return False

    kp2 = max(32, triton.next_power_of_2(c_in))
    props = torch.cuda.get_device_properties(x.device)
    shared_block = props.shared_memory_per_block_optin
    shared_sm = getattr(props, "shared_memory_per_multiprocessor", shared_block)
    up_k = 32 if dot_dtype == torch.float32 and kp2 > 128 else kp2
    bk = 32
    staged_bytes = 2 * max(up_k, bk) * dot_dtype.itemsize
    if (
        dot_dtype == torch.bfloat16
        and max_rows >= 64
        and (64 + 64) * kp2 * 2 <= shared_block
    ):
        up_bm, up_bn, up_nw, up_ns = 64, 64, 4, 2
    elif max_rows >= 32 and (32 + 64) * staged_bytes <= min(
        shared_block, shared_sm // 2
    ):
        up_bm, up_bn, up_nw, up_ns = 32, 64, 4, 1
    elif (16 + 32) * staged_bytes <= min(shared_block, shared_sm):
        up_bm, up_bn, up_nw, up_ns = 16, 32, 4, 1
    else:
        return False

    if (
        dot_dtype == torch.bfloat16
        and max_rows >= 64
        and (64 + 128) * 64 * 2 * 2 <= shared_block
    ):
        dn_bm, dn_bn, dn_bk, dn_nw, dn_ns = 64, 128, 64, 8, 3
    else:
        dn_bm, dn_bn, dn_bk, dn_nw, dn_ns = up_bm, up_bn, bk, 4, 1

    rows = x.numel() // c_in
    align_bm = max(up_bm, dn_bm)
    chunk_rows = min(
        rows, max_rows - max_rows % align_bm if max_rows >= align_bm else max_rows
    )
    up_w = up_weight.to(dot_dtype) if up_weight.dtype != dot_dtype else up_weight
    up_b = up_bias.to(dot_dtype) if up_bias.dtype != dot_dtype else up_bias
    dn_w = down_weight.to(dot_dtype) if down_weight.dtype != dot_dtype else down_weight
    dn_b = down_bias.to(dot_dtype) if down_bias.dtype != dot_dtype else down_bias

    with torch.cuda.device(x.device):
        hidden = torch.empty((chunk_rows, h), device=x.device, dtype=dot_dtype)
        for row_start in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - row_start)
            _relu_transition_up_kernel[
                (triton.cdiv(count, up_bm), triton.cdiv(h, up_bn))
            ](
                x,
                ln_weight,
                ln_bias,
                up_w,
                up_b,
                hidden,
                count,
                row_start,
                eps,
                CIN=c_in,
                KP2=kp2,
                H=h,
                BM=up_bm,
                BN=up_bn,
                num_warps=up_nw,
                num_stages=up_ns,
                enable_fp_fusion=False,
            )
            if add_residual and row_start == 0:
                torch.autograd.graph.increment_version(output)
            _transition_down_kernel[
                (triton.cdiv(count, dn_bm), triton.cdiv(c_in, dn_bn))
            ](
                hidden,
                dn_w,
                output,
                count,
                row_start,
                CIN=c_in,
                H=h,
                BM=dn_bm,
                BN=dn_bn,
                BK=dn_bk,
                ADD_RESIDUAL=add_residual,
                bias_ptr=dn_b,
                mask_ptr=mask,
                num_warps=dn_nw,
                num_stages=dn_ns,
                enable_fp_fusion=False,
            )
    return True


def try_add_relu_transition_residual_(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    up_weight: torch.Tensor,
    up_bias: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor,
    eps: float,
    *,
    chunk_budget_bytes: int = _MAX_GATE_BYTES,
) -> bool:
    """Add the biased ReLU Transition in place using a bounded hidden scratch."""
    return _run_relu_transition(
        x,
        x,
        mask,
        ln_weight,
        ln_bias,
        up_weight,
        up_bias,
        down_weight,
        down_bias,
        eps,
        add_residual=True,
        chunk_budget_bytes=chunk_budget_bytes,
    )


def try_relu_transition(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    up_weight: torch.Tensor,
    up_bias: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor,
    eps: float,
    *,
    chunk_budget_bytes: int = _MAX_GATE_BYTES,
) -> torch.Tensor | None:
    """Evaluate the biased ReLU Transition out-of-place using a bounded scratch."""
    if not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16):
        return None
    out_dtype = (
        torch.float32
        if mask is not None and mask.dtype == torch.float32
        else (
            torch.bfloat16
            if torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and mask is None
            and x.dtype == torch.bfloat16
            else x.dtype
        )
    )
    output = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    if _run_relu_transition(
        x,
        output,
        mask,
        ln_weight,
        ln_bias,
        up_weight,
        up_bias,
        down_weight,
        down_bias,
        eps,
        add_residual=False,
        chunk_budget_bytes=chunk_budget_bytes,
    ):
        return output
    return None


def _chunked_transition(
    x,
    ln_weight,
    ln_bias,
    wa,
    wb,
    wo,
    output,
    eps,
    kp2,
    dot_dtype,
    budget,
    add_residual,
    use_hybrid_bf16,
):
    rows, c_in = x.shape
    h = wa.shape[0]
    bm, bn = 32, 64
    dn_bm, dn_bn, dn_bk, dn_nw, dn_ns = 32, 64, 64, 4, 1
    gate_nw, gate_ns = 4, 1
    if dot_dtype == torch.bfloat16:
        shared_limit = torch.cuda.get_device_properties(
            x.device
        ).shared_memory_per_block_optin
        row_bytes = kp2 * dot_dtype.itemsize
        if (64 + 2 * bn) * row_bytes <= shared_limit:
            bm = 64
        while bn > 16 and (bm + 2 * bn) * row_bytes > shared_limit:
            bn //= 2
        if not use_hybrid_bf16 and (bm + 2 * bn) * row_bytes * 2 <= shared_limit:
            gate_ns = 2
        if (64 + 128) * 64 * 2 * 2 <= shared_limit:
            dn_bm, dn_bn, dn_bk, dn_nw, dn_ns = 64, 128, 64, 8, 3
        else:
            dn_bm, dn_bn, dn_bk, dn_nw, dn_ns = bm, bn, 64, 4, 1
    bytes_per_row = h * dot_dtype.itemsize
    budget_per_row = bytes_per_row + (c_in * x.element_size() if use_hybrid_bf16 else 0)
    max_rows = max(1, min(budget // budget_per_row, _MAX_GATE_BYTES // bytes_per_row))
    align_bm = max(bm, dn_bm) if not use_hybrid_bf16 else bm
    if max_rows >= align_bm:
        max_rows -= max_rows % align_bm
    chunk_rows = min(rows, max_rows)
    gate = torch.empty((chunk_rows, h), device=x.device, dtype=dot_dtype)
    wa_cast = wa.to(dot_dtype) if wa.dtype != dot_dtype else wa
    wb_cast = wb.to(dot_dtype) if wb.dtype != dot_dtype else wb
    wo_cast = wo.to(dot_dtype) if wo.dtype != dot_dtype else wo
    if use_hybrid_bf16:
        ln_weight = ln_weight.to(x.dtype)
        ln_bias = ln_bias.to(x.dtype)
        down_weight = wo_cast.transpose(0, 1)
    for row_start in range(0, rows, chunk_rows):
        count = min(chunk_rows, rows - row_start)
        grid_m = triton.cdiv(count, bm)
        source, source_start = x, row_start
        if use_hybrid_bf16:
            with torch.autocast("cuda", enabled=False):
                source = torch.nn.functional.layer_norm(
                    x.narrow(0, row_start, count), (c_in,), ln_weight, ln_bias, eps
                )
            source_start = 0
        _transition_gate_kernel[(grid_m, triton.cdiv(h, bn))](
            source,
            ln_weight,
            ln_bias,
            wa_cast,
            wb_cast,
            gate,
            count,
            source_start,
            eps,
            CIN=c_in,
            KP2=kp2,
            H=h,
            BM=bm,
            BN=bn,
            PRE_NORMALIZED=use_hybrid_bf16,
            num_warps=gate_nw,
            num_stages=gate_ns,
            enable_fp_fusion=not use_hybrid_bf16,
        )
        if use_hybrid_bf16:
            del source
            torch.mm(gate[:count], down_weight, out=output.narrow(0, row_start, count))
            continue
        _transition_down_kernel[(triton.cdiv(count, dn_bm), triton.cdiv(c_in, dn_bn))](
            gate,
            wo_cast,
            output,
            count,
            row_start,
            CIN=c_in,
            H=h,
            BM=dn_bm,
            BN=dn_bn,
            BK=dn_bk,
            ADD_RESIDUAL=add_residual,
            num_warps=dn_nw,
            num_stages=dn_ns,
            enable_fp_fusion=True,
        )

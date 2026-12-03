"""CUDA BF16 and FP32 outer-product mean with a bounded two-stage workspace."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-CUDA builds
    triton = None


# At most 64 MiB of rounded outer products, shared by every launch pair.
_WORKSPACE_BYTES = 64 * 1024**2

if triton is not None:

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
        # Group adjacent right residues under the same left residue. Each tile
        # writes its channels directly into the pair-major projection layout.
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
        # Round to the projection's output dtype before dividing by norm.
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
        pairs, chunk_size * right, _WORKSPACE_BYTES // (a.element_size() * ha * hb)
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
                # Later launch failures can leave earlier tiles updated.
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

"""Fused BF16 residue pair recycling for eager CUDA inference."""

import torch
import triton
import triton.language as tl

from cryozeta.kernels.triton_pair_projection import layer_norm, project


@triton.jit
def _first_cycle_projection(ln_w, ln_b, weight, update, eps):
    k = tl.arange(0, 128)
    scale = tl.load(ln_w + k).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(ln_b + k).to(tl.bfloat16).to(tl.float32)
    normalized = layer_norm(tl.zeros((16, 128), tl.float32), scale, bias, eps, 128)
    value, h = project(normalized, weight, 128, 128)
    rows = tl.arange(0, 16)[:, None]
    tl.store(update + rows * 0 + h[None, :], value, rows == 0)


@triton.jit(do_not_specialize=["elements"])
def _first_cycle_residual(init, update, out, elements, BLOCK: tl.constexpr):
    element = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(init + element, element < elements, 0).to(tl.float32)
    value = tl.load(update + element % 128).to(tl.float32)
    tl.store(out + element, base + value, element < elements)


@triton.jit(do_not_specialize=["rows"])
def _recycle_pair(init, prev, ln_w, ln_b, weight, out, rows, eps):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    valid = row[:, None] < rows
    k = tl.arange(0, 128)
    values = tl.load(prev + row[:, None] * 128 + k[None, :], valid, 0).to(tl.float32)
    scale = tl.load(ln_w + k).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(ln_b + k).to(tl.bfloat16).to(tl.float32)
    norm = layer_norm(values, scale, bias, eps, 128)
    update, h = project(norm, weight, 128, 128)
    indices = row[:, None] * 128 + h[None, :]
    residual = tl.load(init + indices, valid, 0).to(tl.float32)
    # The whole channel row is read by this CTA before any output is stored.
    tl.store(out + indices, residual + update.to(tl.bfloat16).to(tl.float32), valid)


def recycle_pair(
    init: torch.Tensor, prev: torch.Tensor | None, norm, projection
) -> torch.Tensor:
    """Recycle the previous disposable pair, or start from an implicit zero pair."""
    with torch.cuda.device(init.device):
        if prev is None:
            # Learned LayerNorm bias can survive zero input. Project one row
            # and broadcast the BF16 update without allocating a zero pair.
            update = init.new_empty(128)
            _first_cycle_projection[(1,)](
                norm.weight,
                norm.bias,
                projection.weight,
                update,
                norm.eps,
                enable_fp_fusion=False,
                num_stages=1,
            )
            output = torch.empty_like(init)
            _first_cycle_residual[(triton.cdiv(init.numel(), 512),)](
                init,
                update,
                output,
                init.numel(),
                512,
            )
            return output

        # An alias cannot be reused: z_init is needed by every subsequent cycle.
        reuse = prev.untyped_storage().data_ptr() != init.untyped_storage().data_ptr()
        output = prev if reuse else torch.empty_like(init)
        rows = init.numel() // 128
        _recycle_pair[(triton.cdiv(rows, 16),)](
            init,
            prev,
            norm.weight,
            norm.bias,
            projection.weight,
            output,
            rows,
            norm.eps,
            enable_fp_fusion=False,
            num_stages=1,
        )
        if reuse:
            torch.autograd.graph.increment_version(prev)
        return output

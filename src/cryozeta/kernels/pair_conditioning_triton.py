"""Fused normalization and projection for diffusion pair conditioning."""

import torch

from cryozeta.kernels.relpos_triton import tl, triton

if triton is not None:

    @triton.jit(do_not_specialize=["rows"])
    def _pair_projection_kernel(
        Trunk,
        Relpos,
        Gamma,
        Beta,
        Weight,
        Out,
        rows,
        eps,
        C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, C)
        # A CTA loads both input halves as FP32. The affine transform and dot
        # consume them directly, avoiding an FP32 trunk cast or concat buffer.
        # Trunk and output point into a single Python-side tile, so these local
        # offsets fit in int32 even when the backing pair tensor exceeds 2^31.
        offset = m[:, None] * C + k[None, :]
        trunk = tl.load(Trunk + offset, m[:, None] < rows, 0).to(tl.float32)
        relpos = tl.load(Relpos + offset, m[:, None] < rows, 0).to(tl.float32)
        mean = (tl.sum(trunk, 1) + tl.sum(relpos, 1)) / (2 * C)
        trunk -= mean[:, None]
        relpos -= mean[:, None]
        var = (tl.sum(trunk * trunk, 1) + tl.sum(relpos * relpos, 1)) / (2 * C)
        rstd = tl.rsqrt(var + eps)
        g0 = tl.load(Gamma + k)
        b0 = tl.load(Beta + k)
        g1 = tl.load(Gamma + C + k)
        b1 = tl.load(Beta + C + k)
        x0 = trunk * rstd[:, None] * g0[None, :] + b0[None, :]
        x1 = relpos * rstd[:, None] * g1[None, :] + b1[None, :]
        weight_offset = n[:, None] * (2 * C) + k[None, :]
        w0 = tl.load(Weight + weight_offset)
        w1 = tl.load(Weight + weight_offset + C)
        dtype: tl.constexpr = Out.dtype.element_ty
        acc = tl.dot(x0.to(dtype), tl.trans(w0.to(dtype)), input_precision="ieee")
        acc = tl.dot(x1.to(dtype), tl.trans(w1.to(dtype)), acc, input_precision="ieee")
        tl.store(Out + m[:, None] * C + n[None, :], acc, m[:, None] < rows)


def project_pair_conditioning(
    trunk: torch.Tensor,
    relpos: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
) -> None:
    rows, channels = trunk.shape
    with torch.cuda.device(trunk.device):
        _pair_projection_kernel[(triton.cdiv(rows, 16), channels // 32)](
            trunk,
            relpos,
            gamma,
            beta,
            weight,
            output,
            rows,
            eps,
            channels,
            16,
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )

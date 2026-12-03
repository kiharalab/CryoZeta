"""CUDA routing and numerical checks for default full-Triton OuterProductMean."""

import pytest
import torch

from cryozeta.model.modules.opm import use_triton_opm
from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("transposed", [False, True])
def test_opm_projection_kernel_matches_pytorch_pointwise(transposed):
    """Preserve original (1027, 1031, 256) pointwise rtol=0.008, atol=0.004 gate on _opm_project_in."""
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    import triton

    from cryozeta.kernels.opm_triton import _opm_project_in

    torch.manual_seed(12)
    module = OuterProductMean(256, 4, 128).cuda().eval()
    shape = (1027, 1031, 256)
    if transposed:
        m = torch.randn(
            shape[1], shape[0], shape[2], device="cuda", dtype=torch.bfloat16
        ).transpose(0, 1)
    else:
        m = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        module.layer_norm.bias.normal_(std=0.2)
        ln = module.layer_norm(m)
        s_dim, n_dim, c_m = m.shape
        c_h = module.c_hidden
        ln_w = module.layer_norm.weight.float().contiguous()
        ln_b = module.layer_norm.bias.float().contiguous()
        for linear in (module.linear_1, module.linear_2):
            expected = linear(ln).transpose(0, 1).contiguous()
            out_buf = torch.empty(
                (n_dim * c_h, s_dim), device="cuda", dtype=torch.bfloat16
            )
            w = linear.weight.to(torch.bfloat16).contiguous()
            b = linear.bias.to(torch.bfloat16).contiguous()
            _opm_project_in[(triton.cdiv(s_dim, 32), n_dim)](
                m,
                m,
                ln_w,
                ln_b,
                w,
                b,
                out_buf,
                s_dim,
                s_dim,
                m.stride(0),
                m.stride(1),
                0,
                n_dim,
                0,
                0,
                module.layer_norm.eps,
                CM=c_m,
                KP2=256,
                H=c_h,
                BS=32,
                BH=64,
                OUT_TRANSPOSED=True,
                HAS_BIAS=True,
                HAS_MASK=False,
                FP32_K_TILED=False,
                PRECISION="ieee",
                num_warps=4,
                num_stages=1,
            )
            out = out_buf.view(n_dim, c_h, s_dim).transpose(1, 2).contiguous()
            assert out.shape == expected.shape
            error_sq = out.new_zeros((), dtype=torch.float32)
            ref_sq = torch.zeros_like(error_sq)
            for actual, reference in zip(
                out.split(64), expected.split(64), strict=True
            ):
                torch.testing.assert_close(actual, reference, rtol=0.008, atol=0.004)
                error_sq += (actual.float() - reference.float()).square().sum()
                ref_sq += reference.float().square().sum()
            assert (error_sq / ref_sq).sqrt().item() < 0.001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_opm_forward_dispatches_fused_triton_by_default(
    monkeypatch, transposed, with_residual
):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels import opm_triton

    torch.manual_seed(12)
    module = OuterProductMean(256, 128, 128).cuda().eval()
    shape = (131, 137, 256)
    if transposed:
        m = torch.randn(
            shape[1], shape[0], shape[2], device="cuda", dtype=torch.bfloat16
        ).transpose(0, 1)
    else:
        m = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    launches = []
    orig = opm_triton.try_outer_product_mean

    def spy(*args, **kwargs):
        launches.append(True)
        return orig(*args, **kwargs)

    monkeypatch.setattr(opm_triton, "try_outer_product_mean", spy)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        module.layer_norm.bias.normal_(std=0.2)
        module.linear_out.weight.normal_(std=0.01)
        module.linear_out.bias.normal_(std=0.05)

        residual_orig = (
            torch.randn(shape[1], shape[1], 128, device="cuda", dtype=torch.bfloat16)
            if with_residual
            else None
        )
        residual_ref = residual_orig.clone() if with_residual else None
        residual_act = residual_orig.clone() if with_residual else None

        # Primary baseline: unmodified production PyTorch reference.
        with use_triton_opm(False):
            expected = module(m, residual=residual_ref)

        actual = module(m, residual=residual_act)
        assert launches == [True]
        if with_residual:
            assert actual is residual_act
        assert actual.is_contiguous() and actual.dtype == torch.bfloat16

    # Supplemental FP32 oracle: verify Triton is at least as accurate as PyTorch BF16
    # (production PyTorch linear_out over K=16384 incurs cuBLAS BF16 Split-K error).
    with torch.inference_mode():
        with use_triton_opm(False):
            gt_fp32 = module(
                m.float(),
                residual=None if residual_orig is None else residual_orig.float(),
            )
    triton_err = (actual.float() - gt_fp32).norm() / gt_fp32.norm()
    pytorch_err = (expected.float() - gt_fp32).norm() / gt_fp32.norm()
    assert triton_err <= pytorch_err * 1.02 + 1e-5

    delta = actual.float() - expected.float()
    rel_l2 = (delta.norm() / expected.float().norm()).item()
    assert rel_l2 < (0.002 if with_residual else 0.008), f"rel_l2={rel_l2:.3e}"
    assert delta.abs().max().item() < 0.0625


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
def test_opm_declines_inplace_on_aliased_residual():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    torch.manual_seed(13)
    module = OuterProductMean(32, 32, 16).cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        module.linear_out.weight.normal_(std=0.05)
        buf = torch.randn(19, 19, 32, device="cuda", dtype=torch.bfloat16)
        with use_triton_opm(False):
            expected = module(buf.clone(), residual=buf.clone())
        # Residual aliases input storage -> kernel must not clobber m mid-flight.
        actual = module(buf, residual=buf)
        assert actual is buf
        delta = actual.float() - expected.float()
        assert (delta.norm() / expected.float().norm()).item() < 0.002

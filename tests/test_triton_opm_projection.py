"""CUDA routing and numerical checks for the fused OPM input projection."""

import pytest
import torch

from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("transposed", [False, True])
def test_opm_forward_passes_fused_projections_in_contraction_order(
    monkeypatch, transposed
):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels import opm_triton, pair_projection_triton as kernels

    torch.manual_seed(12)
    module = OuterProductMean(256, 4, 128).cuda().eval()
    module.use_triton_projection = True
    shape = (1027, 1031, 256)
    if transposed:
        m = torch.randn(
            shape[1], shape[0], shape[2], device="cuda", dtype=torch.bfloat16
        )
        m = m.transpose(0, 1)
    else:
        m = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    launches = []
    opm_project = kernels.opm_project

    def fused(*args):
        launches.append(True)
        return opm_project(*args)

    monkeypatch.setattr(kernels, "opm_project", fused)

    def contraction(a, b, *args, use_tf32x3, residual):
        assert not use_tf32x3 and residual is None
        return a, b

    monkeypatch.setattr(opm_triton, "try_triton_opm", contraction)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        module.layer_norm.bias.normal_(std=0.2)
        a, b = module(m)
        assert launches == [True]
        assert a.is_contiguous() and b.is_contiguous()
        for out, linear in ((a, module.linear_1), (b, module.linear_2)):
            expected = linear(module.layer_norm(m)).transpose(0, 1)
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

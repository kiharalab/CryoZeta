"""CUDA routing and numerical checks for default full-Triton OuterProductMean."""

import pytest
import torch

from cryozeta.model.modules.opm import use_triton_opm
from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean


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

        residual_ref = (
            torch.randn(shape[1], shape[1], 128, device="cuda", dtype=torch.bfloat16)
            if with_residual
            else None
        )
        residual_act = residual_ref.clone() if with_residual else None

        prev_reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            with use_triton_opm(False):
                expected = module(m, residual=residual_ref)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                prev_reduced
            )

        actual = module(m, residual=residual_act)
        assert launches == [True]
        if with_residual:
            assert actual is residual_act
        assert actual.is_contiguous() and actual.dtype == torch.bfloat16
        delta = actual.float() - expected.float()
        rel_l2 = (delta.norm() / expected.float().norm()).item()
        assert rel_l2 < 0.001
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

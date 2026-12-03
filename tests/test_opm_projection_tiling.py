"""Regression coverage for batched OPM reference semantics and default Triton OPM."""

import pytest
import torch

from cryozeta.model.modules.opm import use_triton_opm
from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean


@pytest.mark.parametrize("masked", [False, True])
def test_opm_multiple_batch_dimensions_match_flat_batch_and_gradients(masked):
    torch.manual_seed(2)
    opm = OuterProductMean(4, 3, 2).double()
    with torch.no_grad():
        opm.linear_out.weight.normal_()
        opm.linear_out.bias.normal_()
    m = torch.randn(2, 3, 7, 17, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.randint(0, 2, m.shape[:-1], dtype=m.dtype) if masked else None
    actual = opm(m, mask)
    expected = opm(m.flatten(0, 1), None if mask is None else mask.flatten(0, 1))
    assert actual.shape == (2, 3, 17, 17, 3)
    assert torch.equal(actual.flatten(0, 1), expected)
    actual_grad = torch.autograd.grad(actual.square().sum(), m)[0]
    expected_grad = torch.autograd.grad(expected.square().sum(), m)[0]
    assert torch.equal(actual_grad, expected_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_opm_default_triton_matches_reference_ragged_and_masked(transposed, masked):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    torch.manual_seed(11)
    opm = OuterProductMean(64, 128, 32).cuda().eval()
    shape = (73, 69) if not transposed else (69, 73)
    values = torch.randn(*shape, 64, dtype=torch.bfloat16, device="cuda")
    if transposed:
        values = values.transpose(0, 1)
    mask = (
        (torch.rand(values.shape[:-1], device="cuda") > 0.2).to(torch.bfloat16)
        if masked
        else None
    )
    residual = torch.randn(
        values.shape[1], values.shape[1], 128, dtype=torch.bfloat16, device="cuda"
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        opm.linear_out.weight.normal_(std=0.02)
        opm.linear_out.bias.normal_(std=0.05)
        with use_triton_opm(False):
            expected = opm(values, mask=mask, residual=residual.clone())
        actual = opm(values, mask=mask, residual=residual.clone())
    delta = actual.float() - expected.float()
    assert (delta.norm() / expected.float().norm()).item() < 0.002
    assert delta.abs().max().item() < 0.0625

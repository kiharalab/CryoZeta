import pytest
import torch

from cryozeta.model.modules.em_module import InterMultiplicativeUpdate


@pytest.mark.parametrize("outgoing", [False, True])
def test_intermul_cpu_fallback_exact(outgoing):
    module = InterMultiplicativeUpdate(128, 128, 128, 256, _outcomming=outgoing).eval()
    z, p, residual = (
        torch.randn(9, 9, 128),
        torch.randn(7, 7, 128),
        torch.randn(7, 9, 256),
    )
    with torch.no_grad():
        module.linear_z.weight.normal_(std=0.02)
        expected = residual + module(z, p)
        actual = module(z, p, residual=residual, inplace_safe=True)
    assert actual is residual
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("outgoing", [False, True])
@pytest.mark.parametrize("mask_dtype", [None, torch.bfloat16, torch.float32])
def test_intermul_default_triton_matches_reference_bf16(
    monkeypatch, outgoing, mask_dtype
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.kernels import point_residue_triton as kernels

    torch.manual_seed(32)
    module = (
        InterMultiplicativeUpdate(128, 128, 128, 256, _outcomming=outgoing)
        .cuda()
        .eval()
    )
    z = torch.randn(131, 131, 128, device="cuda", dtype=torch.bfloat16)
    p = torch.randn(97, 97, 128, device="cuda", dtype=torch.bfloat16)
    mask = (
        None
        if mask_dtype is None
        else (torch.rand(131, 131, device="cuda") > 0.2).to(mask_dtype)
    )
    residual = torch.randn(97, 131, 256, device="cuda", dtype=torch.bfloat16)

    launches = []
    orig = kernels.try_inter_multiplicative_update

    def spy(*args, **kwargs):
        launches.append(outgoing)
        return orig(*args, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for projection in (module.linear_l_g, module.linear_r_g, module.linear_z):
            projection.weight.normal_(std=0.02)
        monkeypatch.setattr(
            kernels, "try_inter_multiplicative_update", lambda *a, **kw: None
        )
        expected = module(z, p, mask, residual=residual.clone(), inplace_safe=True)
        monkeypatch.setattr(kernels, "try_inter_multiplicative_update", spy)
        version = residual._version
        actual = module(z, p, mask, residual=residual, inplace_safe=True)
    assert launches == [outgoing]
    assert actual is residual
    assert residual._version == version + 1
    delta = actual.float() - expected.float()
    assert (delta.norm() / expected.float().norm()).item() < 0.001
    assert delta.abs().max().item() < 0.032


@pytest.mark.parametrize("outgoing", [False, True])
def test_intermul_default_triton_matches_reference_fp32_and_non_inplace(
    monkeypatch, outgoing
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.kernels import point_residue_triton as kernels

    torch.manual_seed(33)
    module = (
        InterMultiplicativeUpdate(64, 64, 64, 128, _outcomming=outgoing).cuda().eval()
    )
    z = torch.randn(37, 37, 64, device="cuda", dtype=torch.float32)
    p = torch.randn(29, 29, 64, device="cuda", dtype=torch.float32)
    mask = (torch.rand(37, 37, device="cuda") > 0.2).float()
    orig = kernels.try_inter_multiplicative_update
    with torch.no_grad():
        for projection in (module.linear_l_g, module.linear_r_g, module.linear_z):
            projection.weight.normal_(std=0.02)
        monkeypatch.setattr(
            kernels, "try_inter_multiplicative_update", lambda *a, **kw: None
        )
        expected = module(z, p, mask)
        monkeypatch.setattr(kernels, "try_inter_multiplicative_update", orig)
        actual = module(z, p, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

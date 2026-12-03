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
        expected = module(z, p, residual=residual.clone(), inplace_safe=True)
        module.use_triton_output = True
        actual = module(z, p, residual=residual, inplace_safe=True)
    assert actual is residual
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("outgoing", [False, True])
@pytest.mark.parametrize("mask_dtype", [torch.bfloat16, torch.float32])
def test_intermul_sequential_matches_legacy_cuda(monkeypatch, outgoing, mask_dtype):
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
    mask = (torch.rand(131, 131, device="cuda") > 0.2).to(mask_dtype)
    residual = torch.randn(97, 131, 256, device="cuda", dtype=torch.bfloat16)
    reduce = kernels.reduce_gated_pair
    seen = []

    def capture(values, gates, *, outgoing):
        seen.append(reduce(values, gates, outgoing=outgoing))
        return seen[-1]

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for projection in (module.linear_l_g, module.linear_r_g, module.linear_z):
            projection.weight.normal_(std=0.02)
        left = module.linear_l_p(module.layer_norm_in_l(p))
        right = mask[..., None] * module.linear_r_p(module.layer_norm_in_r(z))
        left_gate = module.sigmoid(module.linear_l_g(left))
        right_gate = module.sigmoid(module.linear_r_g(right))
        expected_vectors = (
            reduce(left, left_gate, outgoing=outgoing),
            reduce(right, right_gate, outgoing=outgoing),
        )
        expected = kernels.add_point_residue_update(
            *expected_vectors, module.layer_norm_out, module.linear_z, residual.clone()
        )
        monkeypatch.setattr(kernels, "reduce_gated_pair", capture)
        module.use_triton_output = True
        version = residual._version
        actual = module(z, p, mask, residual=residual, inplace_safe=True)
    assert actual is residual
    assert residual._version == version + 1
    for observed, reference in zip(seen, expected_vectors, strict=True):
        assert torch.equal(observed.view(torch.int16), reference.view(torch.int16))
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

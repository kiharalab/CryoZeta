"""CUDA coverage for the streamed triangle multiplication call path."""

import pytest
import torch

from cryozeta.openfold_local.model.triangular_multiplicative_update import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


@pytest.mark.parametrize("fail_slab", [0, 1, None])
def test_streamed_trimul_marks_version_at_first_write(monkeypatch, fail_slab):
    kernels = pytest.importorskip("cryozeta.kernels.trimul_triton")
    module = TriangleMultiplicationOutgoing(128, 128).eval()
    z = torch.zeros(129, 129, 128, dtype=torch.bfloat16)
    version = z._version
    writes = []
    slab = 0

    class Launch:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, _grid):
            return self.function

    def contract(*_args):
        nonlocal slab
        if slab == fail_slab:
            raise RuntimeError("contraction launch failed")
        slab += 1

    def writeback(*_args, **_kwargs):
        writes.append(z._version)

    monkeypatch.setattr(kernels, "project", Launch(lambda *_a, **_kw: None))
    monkeypatch.setattr(kernels, "contract", Launch(contract))
    monkeypatch.setattr(kernels, "writeback", Launch(writeback))
    with torch.no_grad():
        if fail_slab is None:
            assert kernels._trimul(module, z, None, inplace=True, residual=True) is z
        else:
            with pytest.raises(RuntimeError, match="contraction launch failed"):
                kernels._trimul(module, z, None, inplace=True, residual=True)

    expected_writes = 2 if fail_slab is None else fail_slab
    assert writes == [version + 1] * expected_writes
    assert z._version == version + bool(expected_writes)


def _reference(module, z, mask):
    norm = module.layer_norm_in(z)
    a = module.linear_a_p(norm) * module.linear_a_g(norm).sigmoid()
    b = module.linear_b_p(norm) * module.linear_b_g(norm).sigmoid()
    if mask is not None:
        a.mul_(mask[..., None])
        b.mul_(mask[..., None])
    contracted = module._combine_projections(a, b)
    return (
        module.linear_z(module.layer_norm_out(contracted))
        * module.linear_g(norm).sigmoid()
    )


@pytest.mark.parametrize(
    "layer", [TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming]
)
@pytest.mark.parametrize("masked", [False, True])
@torch.no_grad()
def test_streamed_bf16_trimul(layer, masked, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires an NVIDIA GPU with BF16 Tensor Cores (SM80+)")
    pytest.importorskip("triton")
    module = layer(128, 128).eval().cuda()
    generator = torch.Generator(device="cuda").manual_seed(23)
    for name, parameter in module.named_parameters():
        parameter.normal_(
            mean=1.0 if "layer_norm" in name and name.endswith("weight") else 0.0,
            std=128**-0.5,
            generator=generator,
        )
    z = torch.randn(
        1, 129, 129, 128, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    mask = None
    if masked:
        mask = torch.rand(1, 129, 258, device="cuda", generator=generator)[..., ::2]
        mask[mask < 0.1] = 0

    def check(result, expected):
        delta = result.float() - expected.float()
        assert delta.norm() / expected.float().norm() < 0.002
        assert delta.abs().max() <= 0.0625

    def unexpected_reference(*args, **kwargs):
        pytest.fail("TriangleMultiplicativeUpdate fell back to PyTorch")

    assert module.use_triton_trimul is True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = _reference(module, z, mask)
        monkeypatch.setattr(module, "_combine_projections", unexpected_reference)
        monkeypatch.setattr(module, "_inference_forward", unexpected_reference)
        before = z.clone()
        check(module(z, mask, _add_with_inplace=True), expected)
        assert torch.equal(z, before)

        update_only = z.clone()
        assert module(update_only, mask, inplace_safe=True) is update_only
        check(update_only, expected)

        expected.add_(z)
        version = z._version
        assert module(z, mask, inplace_safe=True, _add_with_inplace=True) is z
        assert z._version == version + 1
        check(z, expected)


@pytest.mark.parametrize(
    "layer", [TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming]
)
@torch.no_grad()
def test_tiled_trimul_dispatches_on_sm80_or_newer(layer, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires an NVIDIA GPU with BF16 Tensor Cores (SM80+)")
    pytest.importorskip("triton")
    module = layer(128, 128).eval().cuda()
    generator = torch.Generator(device="cuda").manual_seed(23)
    module.linear_z.weight.normal_(std=128**-0.5, generator=generator)
    z = torch.randn(
        129, 129, 128, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    mask = torch.rand(129, 129, device="cuda", generator=generator) > 0.25

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Tiled triangle multiplication fell back on an SM80+ device")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = z + _reference(module, z, mask)
        module.use_triton_trimul = False
        module.use_biokernels_trimul = True
        monkeypatch.setattr(module, "_inference_forward", unexpected_fallback)
        result = module(z, mask, inplace_safe=True, _add_with_inplace=True)
    delta = result.float() - expected.float()
    assert delta.norm() / expected.float().norm() < 0.003
    assert delta.abs().max() <= 0.0625

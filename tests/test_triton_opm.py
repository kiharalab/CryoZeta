from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from cryozeta.model.modules.opm import opm_chunked, use_triton_opm
from cryozeta.openfold_local.model.outer_product_mean import OuterProductMean


def _sm80_or_newer():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def _stage_rounded_bf16_opm(a, b, weight, bias, norm):
    # Use FP64 accumulation to isolate BF16 rounding at the operator boundaries.
    outer = torch.einsum("ish,jsk->ijhk", a.double(), b.double()).flatten(-2)
    projected = F.linear(
        outer.bfloat16().double(),
        weight.bfloat16().double(),
        bias.bfloat16().double() if bias is not None else None,
    ).bfloat16()
    return (projected.double() / norm[..., None].double()).bfloat16()


@pytest.mark.parametrize("has_bias", [False, True])
@torch.no_grad()
def test_triton_opm_rectangular_with_broadcast_norm(has_bias):
    if not _sm80_or_newer():
        pytest.skip("Triton OPM requires CUDA SM80 or newer")
    pytest.importorskip("triton")
    torch.manual_seed(20)
    a = torch.randn(19, 33, 17, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(67, 33, 25, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(31, 17 * 25, device="cuda") * 0.05
    bias = torch.randn(31, device="cuda") if has_bias else None
    norm = torch.arange(1, 39, device="cuda", dtype=torch.bfloat16)[::2, None]
    expected = _stage_rounded_bf16_opm(a, b, weight, bias, norm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with (
            use_triton_opm(),
            patch(
                "cryozeta.model.modules.opm.opm_chunked_reference",
                side_effect=AssertionError("Triton OPM did not dispatch"),
            ),
        ):
            actual = opm_chunked(a, b, weight, bias, norm, chunk_size=3)
            residual = torch.randn_like(actual)
            for target in (
                residual,
                residual.float(),
                residual.transpose(0, 1).contiguous().transpose(0, 1),
            ):
                version = target._version
                expected_sum = target + actual
                updated = opm_chunked(
                    a, b, weight, bias, norm, chunk_size=3, residual=target
                )
                assert updated is target and target._version == version + 1
                torch.testing.assert_close(updated, expected_sum, rtol=0, atol=0)
    assert actual.is_contiguous()
    assert actual.dtype == torch.bfloat16
    error = actual.float() - expected.float()
    assert error.norm() / expected.float().norm() < 2e-4
    assert error.abs().max() <= 0.015625


@torch.no_grad()
def test_triton_opm_partial_write_updates_version(monkeypatch):
    if not _sm80_or_newer():
        pytest.skip("Triton OPM requires CUDA SM80 or newer")
    pytest.importorskip("triton")
    from cryozeta.kernels import opm_triton

    a = torch.ones(3, 17, 16, device="cuda", dtype=torch.bfloat16)
    weight = a.new_ones((16, 16 * 16))
    norm = a.new_tensor(1)
    residual = a.new_zeros((3, 3, 16))
    version = residual._version
    projection = opm_triton._opm_project

    class FailSecondWrite:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if args[5] != 0:
                    raise RuntimeError("second OPM tile failed")
                projection[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(opm_triton, "_opm_project", FailSecondWrite())
    with use_triton_opm(), pytest.raises(RuntimeError, match="second OPM tile failed"):
        opm_chunked(a, a, weight, None, norm, chunk_size=1, residual=residual)
    assert residual._version == version + 1
    assert torch.count_nonzero(residual[0]) == 3 * 16
    assert torch.count_nonzero(residual[1:]) == 0


def test_triton_opm_rejects_tf32():
    with pytest.raises(ValueError, match="Unsupported Triton OPM FP32 precision"):
        with use_triton_opm(fp32_precision="tf32"):
            pytest.fail("Triton OPM accepted plain TF32")


@pytest.mark.parametrize("precision", ["ieee", "tf32x3"])
@torch.inference_mode()
def test_triton_opm_fp32_dispatch(precision):
    if not _sm80_or_newer():
        pytest.skip("Triton OPM requires CUDA SM80 or newer")
    pytest.importorskip("triton")
    generator = torch.Generator(device="cuda").manual_seed(22)
    model = OuterProductMean(c_m=29, c_z=23, c_hidden=17).cuda().eval()
    model.linear_out.weight.normal_(std=0.05, generator=generator)
    msa = torch.randn(41, 23, 29, device="cuda", generator=generator)
    with use_triton_opm(False):
        expected = model(msa)
    with (
        use_triton_opm(fp32_precision=precision),
        patch(
            "cryozeta.model.modules.opm.opm_chunked_reference",
            side_effect=AssertionError("Triton OPM did not dispatch"),
        ),
    ):
        actual = model(msa)
    assert actual.dtype == torch.float32
    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 1e-4


@torch.inference_mode()
def test_triton_opm_dispatches_from_outer_product_mean():
    if not _sm80_or_newer():
        pytest.skip("Triton OPM requires CUDA SM80 or newer")
    pytest.importorskip("triton")
    torch.manual_seed(21)
    model = OuterProductMean(c_m=29, c_z=23, c_hidden=17).cuda().eval()
    model.linear_out.weight.normal_(std=0.05)
    model.linear_out.bias.normal_()
    restored = OuterProductMean(c_m=29, c_z=23, c_hidden=17).cuda().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    msa = torch.randn(4097, 17, 29, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with use_triton_opm(False):
            eager = model(msa)
        normalized = model.layer_norm(msa)
        a = model.linear_1(normalized).transpose(0, 1)
        b = model.linear_2(normalized).transpose(0, 1)
        with (
            use_triton_opm(),
            patch(
                "cryozeta.model.modules.opm.opm_chunked_reference",
                side_effect=AssertionError("Triton OPM did not dispatch"),
            ),
        ):
            actual = restored(msa)
    norm = msa.new_full((msa.shape[1], msa.shape[1]), msa.shape[0])
    expected = _stage_rounded_bf16_opm(
        a, b, model.linear_out.weight, model.linear_out.bias, norm
    )
    error = actual.float() - expected.float()
    assert error.norm() / expected.float().norm() < 0.0015
    assert error.abs().max() < 0.002
    eager_error = actual.float() - eager.float()
    assert eager_error.norm() / eager.float().norm() < 0.006
    assert eager_error.abs().max() <= 0.00390625


def test_opm_reference_with_batched_autograd():
    torch.manual_seed(22)
    a = torch.randn(2, 3, 4, 5, 7, requires_grad=True)
    b = torch.randn(2, 3, 4, 5, 7, requires_grad=True)
    w = torch.randn(9, 7 * 7, requires_grad=True)
    bias = torch.randn(9, requires_grad=True)
    norm = torch.rand(2, 3, 4, 4) + 1
    expected = F.linear(
        torch.einsum("...ish,...jsk->...ijhk", a, b).flatten(-2), w, bias
    )
    expected = expected / norm[..., None]
    with use_triton_opm():
        actual = opm_chunked(a, b, w, bias, norm, chunk_size=3)
    torch.testing.assert_close(actual, expected)
    params = (a, b, w, bias)
    for gradient, reference in zip(
        torch.autograd.grad(actual.sum(), params),
        torch.autograd.grad(expected.sum(), params),
        strict=True,
    ):
        torch.testing.assert_close(gradient, reference, atol=3e-5, rtol=3e-5)

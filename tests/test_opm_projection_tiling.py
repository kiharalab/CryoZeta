"""Regression coverage for batched OPM reference semantics."""

import pytest
import torch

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


@pytest.mark.parametrize("transposed", [False, True])
def test_opm_native_projection_tiles_cpu_accuracy(transposed):
    torch.manual_seed(11)
    opm = OuterProductMean(16, 8, 4).bfloat16().eval()
    shape = (67, 19) if not transposed else (19, 67)
    values = torch.randn(*shape, 16, dtype=torch.bfloat16)
    if transposed:
        values = values.transpose(0, 1)
    with torch.no_grad():
        normalized = opm.layer_norm(values)
        expected = [
            project(normalized).transpose(0, 1)
            for project in (opm.linear_1, opm.linear_2)
        ]
        actual = opm._project_by_sequence(values)
    for i, (reference, output) in enumerate(zip(expected, actual, strict=True)):
        assert output.is_contiguous()
        assert _report_projection(f"CPU tiled projection {i}", output, reference) < 0.01


@pytest.mark.parametrize("transposed", [False, True])
def test_opm_native_projection_cuda_default_and_opt_in(monkeypatch, transposed):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.openfold_local.model import outer_product_mean

    torch.manual_seed(11)
    opm = OuterProductMean(256, 4, 128).cuda().eval()
    shape = (1025, 1024) if not transposed else (1024, 1025)
    values = torch.randn(*shape, 256, dtype=torch.bfloat16, device="cuda")
    if transposed:
        values = values.transpose(0, 1)
    residual = torch.zeros(1024, 1024, 4, dtype=torch.bfloat16, device="cuda")
    tiles = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        normalized = opm.layer_norm(values)
        expected = [
            project(normalized).transpose(0, 1).contiguous()
            for project in (opm.linear_1, opm.linear_2)
        ]
        # Hold LN and its output layout fixed to isolate the effect of GEMM M.
        for start, end in ((0, 32), (1024, 1025)):
            short = opm.linear_1(normalized[start:end]).transpose(0, 1)
            _report_projection(
                f"GEMM rows {(end - start) * 1024}", short, expected[0][:, start:end]
            )
        del normalized, short
        hook = opm.layer_norm.register_forward_pre_hook(
            lambda module, args: tiles.append(tuple(args[0].shape))
        )

        projected = []

        def capture_projection(a, b, weight, bias, norm, *, residual):
            assert norm == values.new_full((), values.shape[0]) + opm.eps
            projected.extend((a, b))
            return residual

        monkeypatch.setattr(outer_product_mean, "opm_chunked", capture_projection)
        for tiled in (False, True):
            opm.use_tiled_projection = tiled
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            assert opm(values, residual=residual) is residual
            end.record()
            end.synchronize()
            peak = torch.cuda.max_memory_allocated() - allocated
            reserved = torch.cuda.max_memory_reserved()
            print(
                f"tiled={tiled}, transposed={transposed}, extra allocated MiB={peak / 2**20:.2f}, "
                f"peak reserved MiB={reserved / 2**20:.2f}, ms={start.elapsed_time(end):.2f}"
            )
            expected_tiles = (
                [(32, 1024, 256)] * 32 + [(1, 1024, 256)]
                if tiled
                else [tuple(values.shape)]
            )
            assert tiles == expected_tiles
            for i, (ref, out) in enumerate(zip(expected, projected, strict=True)):
                assert out.is_contiguous()
                if tiled:
                    assert _report_projection(f"tiled projection {i}", out, ref) < 0.01
                else:
                    assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8))
            projected.clear()
            tiles.clear()
        hook.remove()


def _report_projection(label, output, reference):
    different = (output.view(torch.int16) != reference.view(torch.int16)).float().mean()
    reference = reference.float()
    delta = output.float() - reference
    relative_l2 = delta.norm() / reference.norm()
    print(
        f"{label}: mismatch={different.item():.6%}, max_abs={delta.abs().max().item():.6g}, rel_l2={relative_l2.item():.6g}"
    )
    return relative_l2.item()

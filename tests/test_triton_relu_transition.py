"""Coverage of the bounded in-place point-residue ReLU Transition."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from cryozeta.kernels import transition_triton as kernels
from cryozeta.model.modules.em_module import PointResidueTransition


def run_experimental_kernel(layer, x, mask, budget):
    return kernels.try_add_relu_transition_residual_(
        x,
        mask,
        layer.layer_norm.weight,
        layer.layer_norm.bias,
        layer.linear_1.weight,
        layer.linear_1.bias,
        layer.linear_2.weight,
        layer.linear_2.bias,
        layer.layer_norm.eps,
        chunk_budget_bytes=budget,
    )


def test_point_residue_transition_preserves_eager_residual_and_chunking():
    layer = PointResidueTransition(11, 2).eval()
    x = torch.randn(5, 7, 11, requires_grad=True)
    mask = torch.rand(5, 7)
    with torch.no_grad():
        layer.linear_2.weight.normal_()
        expected = x + layer(x, mask, chunk_size=2)
        residual = x.clone()
        out = layer.add_residual(residual, mask, chunk_size=2, inplace_safe=True)
        assert out is residual
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    out = layer.add_residual(x, mask, chunk_size=2)
    assert out is not x
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.sum().backward()
    assert x.grad is not None and layer.linear_2.weight.grad is not None


@pytest.mark.parametrize(
    ("block_bytes", "sm_bytes", "tile_rows"),
    [(64 << 10, 96 << 10, 16), (128 << 10, 228 << 10, 32)],
)
def test_point_residue_transition_workspace_and_partial_failure(
    monkeypatch, block_bytes, sm_bytes, tile_rows
):
    if kernels.triton is None:
        pytest.skip("Requires Triton")

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            shared_memory_per_block_optin=block_bytes,
            shared_memory_per_multiprocessor=sm_bytes,
        ),
    )
    layer = PointResidueTransition(193, 2).eval()
    x = torch.zeros(5, 13, 193, dtype=torch.bfloat16)
    budget = 33 * 386 * x.element_size()
    scratch = []

    class Up:
        def __getitem__(self, grid):
            return self.run

        def run(self, x, ln_w, ln_b, w, b, hidden, count, row_start, *args, **kwargs):
            assert kwargs["BM"] == tile_rows
            assert hidden.shape == (32, 386)
            assert hidden.numel() * hidden.element_size() <= budget
            assert count == 32
            assert row_start == 32 * len(scratch)
            scratch.append(hidden)

    class Down:
        def __getitem__(self, grid):
            return self.run

        def run(self, hidden, w, x, count, row_start, **kwargs):
            assert hidden is scratch[0]
            if row_start:
                raise kernels.TritonError("second chunk failed")
            # Simulate a device write without a PyTorch version increment.
            x.data.view(-1, 193)[:count].fill_(1)

    monkeypatch.setattr(kernels, "_relu_transition_up_kernel", Up())
    monkeypatch.setattr(kernels, "_transition_down_kernel", Down())
    version = x._version
    with torch.no_grad(), pytest.raises(kernels.TritonError, match="second chunk"):
        run_experimental_kernel(layer, x, None, budget)
    assert x._version == version + 1
    assert torch.all(x.view(-1, 193)[:32] == 1)
    assert torch.all(x.view(-1, 193)[32:] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("x_dtype", "autocast", "mask_dtype", "width"),
    [
        (torch.bfloat16, False, torch.bfloat16, 256),
        (torch.bfloat16, True, torch.float32, 71),
        (torch.float32, True, None, 256),
        (torch.float32, False, torch.bool, 135),
    ],
)
@torch.inference_mode()
def test_point_residue_transition_fused_residual(x_dtype, autocast, mask_dtype, width):
    """Original pointwise gate against unmodified production PyTorch reference."""
    if kernels.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80 or newer")
    torch.manual_seed(21)
    layer = PointResidueTransition(width, 2).cuda().eval()
    layer.use_triton = False
    layer.layer_norm.weight.uniform_(0.9, 1.1)
    layer.layer_norm.bias.normal_(std=0.1)
    for linear in (layer.linear_1, layer.linear_2):
        linear.bias.normal_(std=0.1)
    layer.linear_2.weight.normal_(std=(2 * width) ** -0.5)
    x = torch.randn(5, 13, width, device="cuda", dtype=x_dtype)
    mask = None
    if mask_dtype is not None:
        mask = torch.rand(x.shape[:-1], device=x.device)
        mask[mask < 0.3] = 0
        mask = mask.to(mask_dtype)

    is_bf16 = x_dtype == torch.bfloat16 or autocast
    budget = 33 * 2 * width * (2 if is_bf16 else 4)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        expected = x.clone()
        expected.add_(layer(x, mask, chunk_size=2))
        assert run_experimental_kernel(layer, x, mask, budget)
    actual = x
    assert actual.dtype == x_dtype
    if mask is not None:
        torch.testing.assert_close(
            actual[mask == 0], expected[mask == 0], rtol=0, atol=0
        )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.012 if is_bf16 else 2e-5,
        atol=0.008 if is_bf16 else 2e-5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("rows", [65, 65536])
@torch.inference_mode()
def test_point_residue_transition_seeded_rel_l2_and_fp32_oracle(rows):
    """Supplemental seeded diagnostic: production PyTorch rel_l2 (update & output) + FP32 oracle."""
    if kernels.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80 or newer")
    torch.manual_seed(21)
    width = 256
    layer = PointResidueTransition(width, 4).cuda().eval()
    layer.layer_norm.weight.uniform_(0.9, 1.1)
    layer.layer_norm.bias.normal_(std=0.1)
    layer.linear_1.weight.normal_(std=(2 / width) ** 0.5)
    for linear in (layer.linear_1, layer.linear_2):
        linear.bias.normal_(std=0.1)
    layer.linear_2.weight.normal_(std=(4 * width) ** -0.5)

    x = torch.randn(1, rows, width, device="cuda", dtype=torch.bfloat16)
    mask = torch.rand(1, rows, device="cuda")
    mask[mask < 0.3] = 0
    mask = mask.to(torch.bfloat16)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        layer.use_triton = False
        upd_pt = layer(x, mask)
        res_pt = x + upd_pt

        layer.use_triton = True
        upd_tri = layer(x, mask)
        res_tri = x.clone()
        assert layer.add_residual(res_tri, mask, inplace_safe=True) is res_tri

    # Masked residual positions must remain bitwise unchanged.
    torch.testing.assert_close(res_tri[mask == 0], x[mask == 0], rtol=0, atol=0)

    # True FP32 ground truth: Triton FP32 accumulation is at least as accurate as PyTorch BF16.
    layer.use_triton = False
    upd_fp32 = layer(x.float(), mask.float())
    res_fp32 = x.float() + upd_fp32
    tri_fp32_err = (res_tri.float() - res_fp32).norm() / res_fp32.norm()
    pt_fp32_err = (res_pt.float() - res_fp32).norm() / res_fp32.norm()
    assert tri_fp32_err <= pt_fp32_err * 1.02 + 1e-5

    rel_upd = ((upd_tri.float() - upd_pt.float()).norm() / upd_pt.float().norm()).item()
    rel_res = ((res_tri.float() - res_pt.float()).norm() / res_pt.float().norm()).item()
    if rows >= 65536:
        # Without SM120 small-M cuBLAS Split-K, Triton matches production PyTorch tightly.
        assert rel_upd < 2e-4, f"rel_upd={rel_upd:.3e}"
        assert rel_res < 2e-4, f"rel_res={rel_res:.3e}"
    else:
        assert rel_upd < 6e-3, f"rel_upd={rel_upd:.3e}"
        assert rel_res < 5e-3, f"rel_res={rel_res:.3e}"

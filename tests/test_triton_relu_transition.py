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
    if kernels.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80 or newer")
    torch.manual_seed(21)
    layer = PointResidueTransition(width, 2).cuda().eval()
    layer.layer_norm.weight.uniform_(0.9, 1.1)
    layer.layer_norm.bias.normal_(std=0.1)
    # Reproducibly initialize linear_1.weight (OpenFold init="relu" uses unseeded SciPy RNG).
    layer.linear_1.weight.normal_(std=(2 / width) ** 0.5)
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
        layer.use_triton = False
        expected_pytorch = x.clone()
        expected_pytorch.add_(layer(x, mask, chunk_size=2))
        if is_bf16:
            # Exact FP32-accumulated BF16 reference (avoids cuBLASLt reduced-precision
            # BF16 bias/Split-K epilogue perturbation on aligned widths in CUDA 13.2).
            ln_ref = layer.layer_norm(x).to(torch.bfloat16)
            w1 = layer.linear_1.weight.to(torch.bfloat16)
            b1 = layer.linear_1.bias.to(torch.bfloat16)
            w2 = layer.linear_2.weight.to(torch.bfloat16)
            b2 = layer.linear_2.bias.to(torch.bfloat16)
            with torch.autocast("cuda", enabled=False):
                hidden = torch.relu(
                    (ln_ref.float() @ w1.float().T + b1.float()).to(torch.bfloat16)
                )
                update = (hidden.float() @ w2.float().T + b2.float()).to(torch.bfloat16)
                if mask is not None:
                    update = update * mask.unsqueeze(-1)
                expected_exact_bf16 = (x + update).to(x_dtype)
        else:
            expected_exact_bf16 = expected_pytorch

        actual = x.clone()
        assert run_experimental_kernel(layer, actual, mask, budget)

        # Also verify normal default dispatch via PointResidueTransition.add_residual.
        layer.use_triton = True
        default_out = x.clone()
        assert (
            layer.add_residual(default_out, mask, chunk_size=2, inplace_safe=True)
            is default_out
        )

    assert actual.dtype == x_dtype
    torch.testing.assert_close(default_out, actual, rtol=0, atol=0)
    if mask is not None:
        torch.testing.assert_close(
            actual[mask == 0], expected_pytorch[mask == 0], rtol=0, atol=0
        )
    torch.testing.assert_close(
        actual,
        expected_exact_bf16,
        rtol=0.012 if is_bf16 else 2e-5,
        atol=0.008 if is_bf16 else 2e-5,
    )
    if is_bf16:
        # True FP32 ground truth: verify Triton is at least as accurate as PyTorch BF16.
        xf = x.float()
        ln_f = torch.nn.functional.layer_norm(
            xf,
            (width,),
            layer.layer_norm.weight.float(),
            layer.layer_norm.bias.float(),
            layer.layer_norm.eps,
        )
        h_f = torch.relu(
            torch.nn.functional.linear(
                ln_f, layer.linear_1.weight.float(), layer.linear_1.bias.float()
            )
        )
        y_f = torch.nn.functional.linear(
            h_f, layer.linear_2.weight.float(), layer.linear_2.bias.float()
        )
        if mask is not None:
            y_f = y_f * mask.float().unsqueeze(-1)
        fp32_truth = xf + y_f
        triton_err = (actual.float() - fp32_truth).norm() / fp32_truth.norm()
        pytorch_err = (expected_pytorch.float() - fp32_truth).norm() / fp32_truth.norm()
        assert triton_err <= pytorch_err * 1.05 + 1e-5

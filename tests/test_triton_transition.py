from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from cryozeta.kernels import transition_triton
from cryozeta.model.modules.primitives import Transition


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("dtype", "autocast", "c_in", "n"),
    [
        (torch.bfloat16, True, 128, 4),
        (torch.bfloat16, False, 384, 4),
        (torch.float32, True, 64, 4),
        (torch.float32, False, 128, 2),
        (torch.float32, False, 384, 2),
    ],
)
def test_budget_dispatches_tiled_transition(monkeypatch, dtype, autocast, c_in, n):
    if transition_triton.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires a CUDA device supported by the Transition kernel")

    torch.manual_seed(5)
    x = torch.randn(3, 23, c_in, device="cuda", dtype=dtype)
    weight_dtype = dtype if not autocast else torch.float32
    layer = Transition(c_in, n).eval().to(device="cuda", dtype=weight_dtype)
    reference = Transition(c_in, n).eval().to(device="cuda", dtype=weight_dtype)
    reference.inference_use_chunked_triton = False
    bf16 = dtype == torch.bfloat16 or autocast
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast),
    ):
        layer.layernorm1.weight.uniform_(0.9, 1.1)
        layer.layernorm1.bias.normal_(std=0.1)
        layer.linear_no_bias.weight.normal_(std=(n * c_in) ** -0.5)
        reference.load_state_dict(layer.state_dict(), strict=True)
        norm = reference.layernorm1(x)
        a = reference.linear_no_bias_a(norm)
        b = reference.linear_no_bias_b(norm)
        expected = reference.linear_no_bias(F.silu(a) * b).to(dtype)
        torch.testing.assert_close(reference(x), expected, rtol=0, atol=0)

        # Force two full 32-row chunks followed by a partial chunk.
        layer.inference_chunk_budget_bytes = n * c_in * (2 if bf16 else 4) * 32
        with monkeypatch.context() as patch:

            def fail_if_eager(*args, **kwargs):
                pytest.fail("Configured Transition used the PyTorch fallback")

            patch.setattr(layer.layernorm1, "forward", fail_if_eager)
            actual = layer(x)
        assert actual.shape == x.shape and actual.dtype == dtype
        error = actual.float() - expected.float()
        relative_l2 = error.norm() / expected.float().norm()
        assert relative_l2 < (0.005 if bf16 else 0.00001)
        assert error.abs().max() < (0.008 if bf16 else 0.00001)

        # Confidence can keep native chunking without enabling the generic fusion.
        layer.inference_use_chunked_triton = False
        with monkeypatch.context() as patch:

            def fail_if_triton(*args, **kwargs):
                pytest.fail("Native chunking dispatched Triton")

            patch.setattr(transition_triton, "try_fused_transition", fail_if_triton)
            eager = layer(x)
        reference.inference_chunk_budget_bytes = layer.inference_chunk_budget_bytes
        reference.inference_use_chunked_triton = False
        torch.testing.assert_close(eager, reference(x), rtol=0, atol=0)

    # Eval calls with autograd enabled still use the PyTorch implementation.
    if not autocast:
        layer.inference_use_chunked_triton = True
        y = layer(x.requires_grad_())
        assert y.grad_fn is not None
        y.sum().backward()
        assert x.grad is not None and layer.linear_no_bias.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@torch.inference_mode()
def test_confidence_transition_dispatch_on_ampere_or_newer(monkeypatch):
    if transition_triton.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80 or newer")
    layer = Transition(128, 4).eval().cuda()
    layer.linear_no_bias.weight.normal_(std=512**-0.5)
    x = torch.randn(71, 128, device="cuda")
    reference = layer(x)
    layer.inference_hidden_budget_bytes = 1024**3
    layer.inference_use_chunked_triton = False

    def fail_if_eager(*args, **kwargs):
        pytest.fail("Confidence Transition used the PyTorch fallback")

    monkeypatch.setattr(layer.layernorm1, "forward", fail_if_eager)
    actual = layer(x)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("autocast", [False, True])
@torch.inference_mode()
def test_hybrid_bf16_transition_preserves_reference_rounding(autocast):
    if transition_triton.triton is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80 or newer")
    torch.manual_seed(19)
    c_in, n = 128, 4
    layer = (
        Transition(c_in, n)
        .eval()
        .to(device="cuda", dtype=torch.float32 if autocast else torch.bfloat16)
    )
    layer.inference_use_chunked_triton = False
    layer.layernorm1.weight.uniform_(0.9, 1.1)
    layer.layernorm1.bias.normal_(std=0.1)
    layer.linear_no_bias.weight.normal_(std=(n * c_in) ** -0.5)
    x = torch.randn(145, c_in, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        # Use the same GEMM batch sizes as the hybrid route. cuBLAS can
        # select different BF16 reduction paths for an unchunked call.
        expected = torch.cat([layer(chunk) for chunk in x.split(64, dim=0)])
        actual = transition_triton.try_fused_transition(
            x,
            layer.layernorm1.weight,
            layer.layernorm1.bias,
            layer.linear_no_bias_a.weight,
            layer.linear_no_bias_b.weight,
            layer.linear_no_bias.weight,
            layer.layernorm1.eps,
            chunk_budget_bytes=64 * (c_in + n * c_in) * x.element_size(),
            use_hybrid_bf16=True,
        )
    assert actual is not None and actual.dtype == x.dtype
    assert torch.equal(x, original)
    delta = actual.float() - expected.float()
    assert delta.norm() / expected.float().norm() < 5e-4


def test_inplace_transition_propagates_failure_after_partial_write(monkeypatch):
    if transition_triton.triton is None:
        pytest.skip("Requires Triton")

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def fail_after_first_chunk(x, ln_w, ln_b, wa, wb, wo, out, *args):
        out[:32].add_(1)
        raise transition_triton.TritonError("second chunk failed")

    monkeypatch.setattr(
        transition_triton, "_chunked_transition", fail_after_first_chunk
    )
    layer = Transition(128, 2).eval()
    layer.inference_chunk_budget_bytes = 32 * 256 * 4
    x = torch.zeros(33, 128)
    with (
        torch.no_grad(),
        pytest.raises(transition_triton.TritonError, match="second chunk"),
    ):
        layer.add_fused_residual_(x)
    assert torch.all(x[:32] == 1)
    assert torch.all(x[32:] == 0)

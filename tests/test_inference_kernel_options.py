import pytest
import torch

from cryozeta.model.modules.confidence import ConfidenceHead
from cryozeta.openfold_local.model.triangular_attention import TriangleAttention
from cryozeta.openfold_local.model.triangular_multiplicative_update import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


def test_triangle_attention_preserves_cpu_fallback_and_autograd():
    layer = TriangleAttention(8, 4, 2).eval()
    x = torch.randn(5, 5, 8)
    with torch.no_grad():
        layer.mha.linear_o.weight.normal_()
        out = layer(x, chunk_size=2)
        res = layer.add_residual(x.clone(), chunk_size=2, inplace_safe=True)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(res, x + out, rtol=0, atol=0)

    layer.train()
    x_grad = torch.randn(5, 5, 8, requires_grad=True)
    y = layer.add_residual(x_grad, chunk_size=2, inplace_safe=False)
    y.square().mean().backward()
    assert x_grad.grad is not None


@pytest.mark.parametrize(
    "layer", [TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming]
)
def test_streamed_trimul_strided_mask_and_residual(layer):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer for streamed TriMul")

    z = torch.randn(1, 129, 129, 128, dtype=torch.bfloat16, device="cuda")
    mask = (torch.rand(1, 129, 258, device="cuda") > 0.1)[..., ::2]
    module = layer(c_z=128, c_hidden=128).eval().cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        module.linear_z.weight.normal_(std=128**-0.5)
        expected = module(z, mask.contiguous())
        expected_residual = z + expected
        actual = module(z, mask, inplace_safe=True, _add_with_inplace=True)
        assert torch.isfinite(expected).all() and expected.count_nonzero() > 0
        assert torch.equal(actual, expected_residual)


def test_confidence_transition_is_opt_in():
    default = ConfidenceHead(n_blocks=1)
    triton = ConfidenceHead(n_blocks=1, use_triton_transition=True)
    assert not default.pairformer_stack.blocks[
        0
    ].pair_transition.inference_use_chunked_triton
    assert not triton.pairformer_stack.blocks[
        0
    ].pair_transition.inference_use_chunked_triton
    assert (
        default.pairformer_stack.blocks[0].pair_transition.inference_hidden_budget_bytes
        is None
    )
    assert (
        triton.pairformer_stack.blocks[0].pair_transition.inference_hidden_budget_bytes
        == 1024**3
    )

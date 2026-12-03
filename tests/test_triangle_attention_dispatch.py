import pytest
import torch

from cryozeta.openfold_local.model.primitives import Attention
from cryozeta.openfold_local.model.triangular_attention import TriangleAttention


@pytest.mark.parametrize("chunk_size", [None, 2])
@pytest.mark.parametrize("use_lma", [False, True])
def test_triangle_mask_matches_cpu_fallback(chunk_size, use_lma):
    torch.manual_seed(4)
    triangle = TriangleAttention(8, 4, 2, starting=False).eval()
    x = torch.randn(5, 5, 8)
    mask = torch.rand(5, 5) > 0.3
    with torch.no_grad():
        triangle.mha.linear_o.weight.normal_()
        expected = triangle(x, mask, chunk_size=chunk_size, use_lma=use_lma)
        actual = triangle(
            x,
            mask,
            chunk_size=chunk_size,
            use_lma=use_lma,
            use_memory_efficient_kernel=True,
            use_deepspeed_evo_attention=True,
        )
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("chunk_size", [None, 11])
def test_triangle_cuda_dispatch_preserves_batched_mask_and_bias(
    monkeypatch, starting, chunk_size
):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    from cryozeta.kernels import triattn_triton

    torch.manual_seed(15)
    layer = TriangleAttention(32, 16, 2, starting=starting).eval().cuda()
    x = torch.randn(2, 37, 37, 32, device="cuda", dtype=torch.bfloat16)
    mask = (torch.rand(2, 37, 74, device="cuda")[..., ::2] > 0.3).float()
    mask[:, 0, :] = 0
    mask[:, :, 1] = 0
    mask[..., 2, 2] = 0.5
    if not starting:
        mask = mask[:1]
    calls = []
    original = triattn_triton.try_triangle

    def trace(q, k, v, biases):
        assert biases[1].size(-4) == 1
        result = original(q, k, v, biases)
        assert result is not None
        assert result.transpose(-2, -3).is_contiguous()
        calls.append(True)
        return result

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.mha.linear_o.weight.normal_(std=32**-0.5)
        monkeypatch.setattr(triattn_triton, "try_triangle", lambda *a, **kw: None)
        expected = layer(x, mask, chunk_size=chunk_size)
        monkeypatch.setattr(triattn_triton, "try_triangle", trace)
        actual = layer(
            x, mask, chunk_size=chunk_size, inplace_safe=chunk_size is not None
        )
    assert calls
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Triton")
def test_triangle_attention_row_chunk_dispatches_beyond_4096(monkeypatch):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    from cryozeta.kernels import triattn_triton

    torch.manual_seed(21)
    length = 4097
    layer = Attention(16, 16, 16, 16, 1).eval().cuda()
    layer.inf = 1e9
    x = torch.randn(2, length, 16, device="cuda", dtype=torch.bfloat16)
    keep = torch.rand(2, 1, 1, length, device="cuda") > 0.15
    bias = torch.randn(1, 1, length, length, device="cuda", dtype=x.dtype)
    original = triattn_triton.try_triangle
    launches = []

    def trace(*args):
        result = original(*args)
        assert result is not None
        launches.append(True)
        return result

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.linear_o.weight.normal_(std=16**-0.5)
        monkeypatch.setattr(triattn_triton, "try_triangle", lambda *a, **kw: None)
        expected = layer(x, x, [keep, bias], triangle_mask_is_raw=True)
        monkeypatch.setattr(triattn_triton, "try_triangle", trace)
        actual = layer(x, x, [keep, bias], triangle_mask_is_raw=True)
    assert launches == [True]
    torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.025)

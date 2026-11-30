import pytest
import torch

from cryozeta.model.modules.transformer import AttentionPairBias


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("batched", [False, True])
def test_pair_bias_cuda_projection_and_attention(monkeypatch, batched):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    from cryozeta.kernels import triton_pair_bias, triton_triangle

    torch.manual_seed(9)
    factory = dict(device="cuda", dtype=torch.bfloat16)
    n = 257
    batch = (2,) if batched else ()
    z = torch.randn(*batch, n, n, 128, **factory).transpose(-2, -3)
    a = torch.randn(*batch, n, 192, **factory)
    layer = AttentionPairBias(has_s=False, n_heads=4, c_a=192).cuda().eval()
    fused = AttentionPairBias(has_s=False, n_heads=4, c_a=192).cuda().eval()
    calls = []

    def record(func):
        def traced(*args):
            output = func(*args)
            assert output is not None
            calls.append(func.__name__)
            return output

        return traced

    monkeypatch.setattr(
        triton_pair_bias,
        "try_project_pair_bias",
        record(triton_pair_bias.try_project_pair_bias),
    )
    monkeypatch.setattr(
        triton_triangle, "try_triangle", record(triton_triangle.try_triangle)
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.attention.linear_o.weight.normal_(std=192**-0.5)
        layer.layernorm_z.weight.uniform_(0.75, 1.25)
        layer.layernorm_z.bias.normal_(std=0.2)
        fused.load_state_dict(layer.state_dict(), strict=True)
        fused.use_triton_pair_bias = True
        expected_bias = layer.project_pair_bias(z)
        bias = fused.project_pair_bias(z)
        expected = layer(a, None, z)
        actual = fused(a, None, z)
        cached = fused(a, None, z, cached_attention_bias=bias)
    assert calls == [
        "try_project_pair_bias",
        "try_project_pair_bias",
        "try_triangle",
        "try_triangle",
    ]
    assert bias.is_contiguous()
    torch.testing.assert_close(bias, expected_bias, atol=0.008, rtol=0.015)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.025)
    assert torch.equal(cached, actual)


def test_enabled_pair_bias_keeps_trainable_projection():
    layer = AttentionPairBias(has_s=False, n_heads=2, c_a=32, c_z=16).train()
    layer.use_triton_pair_bias = True
    z = torch.randn(17, 19, 16, requires_grad=True)
    output = layer.project_pair_bias(z)
    output.square().mean().backward()
    assert z.grad is not None
    assert layer.layernorm_z.weight.grad is not None
    assert layer.linear_nobias_z.weight.grad is not None

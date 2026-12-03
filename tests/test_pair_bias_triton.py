import pytest
import torch

from cryozeta.model.modules.transformer import AttentionPairBias


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("batched", [False, True])
def test_pair_bias_cuda_projection_and_attention(monkeypatch, batched):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    from cryozeta.kernels import pair_bias_triton, triattn_triton

    torch.manual_seed(9)
    factory = dict(device="cuda", dtype=torch.bfloat16)
    n = 257
    batch = (2,) if batched else ()
    z = torch.randn(*batch, n, n, 128, **factory).transpose(-2, -3)
    a = torch.randn(*batch, n, 192, **factory)
    layer = AttentionPairBias(has_s=False, n_heads=4, c_a=192).cuda().eval()
    calls = []
    orig_proj = pair_bias_triton.try_project_pair_bias
    orig_attn = triattn_triton.try_triangle

    def record(func):
        def traced(*args):
            output = func(*args)
            assert output is not None
            calls.append(func.__name__)
            return output

        return traced

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.attention.linear_o.weight.normal_(std=192**-0.5)
        layer.layernorm_z.weight.uniform_(0.75, 1.25)
        layer.layernorm_z.bias.normal_(std=0.2)
        monkeypatch.setattr(
            pair_bias_triton, "try_project_pair_bias", lambda *a, **kw: None
        )
        monkeypatch.setattr(triattn_triton, "try_triangle", lambda *a, **kw: None)
        expected_bias = layer.project_pair_bias(z)
        expected = layer(a, None, z)

        monkeypatch.setattr(
            pair_bias_triton, "try_project_pair_bias", record(orig_proj)
        )
        monkeypatch.setattr(triattn_triton, "try_triangle", record(orig_attn))
        bias = layer.project_pair_bias(z)
        actual = layer(a, None, z)
        cached = layer(a, None, z, cached_attention_bias=bias)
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
    z = torch.randn(17, 19, 16, requires_grad=True)
    output = layer.project_pair_bias(z)
    output.square().mean().backward()
    assert z.grad is not None
    assert layer.layernorm_z.weight.grad is not None
    assert layer.linear_nobias_z.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("n", [256, 257])
def test_pair_bias_cuda_non_pow2_head_dim_default(monkeypatch, batched, n):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    from cryozeta.kernels import pair_bias_triton, point_residue_attn_triton

    torch.manual_seed(11)
    factory = dict(device="cuda", dtype=torch.bfloat16)
    batch = (2,) if batched else ()
    z = torch.randn(*batch, n, n, 128, **factory)
    a = torch.randn(*batch, n, 384, **factory)
    # EMPairformerBlock single-attention shape: n_heads=16, c_a=384 -> c_hidden=24.
    layer = AttentionPairBias(has_s=False, n_heads=16, c_a=384, c_z=128).cuda().eval()
    calls = []
    orig_proj = pair_bias_triton.try_project_pair_bias
    orig_attn = point_residue_attn_triton.try_pair_bias_flash_attention

    def record(func):
        def traced(*args, **kwargs):
            out = func(*args, **kwargs)
            assert out is not None
            calls.append(func.__name__)
            return out

        return traced

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.attention.linear_o.weight.normal_(std=384**-0.5)
        layer.layernorm_z.weight.uniform_(0.75, 1.25)
        layer.layernorm_z.bias.normal_(std=0.2)
        monkeypatch.setattr(
            pair_bias_triton, "try_project_pair_bias", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            point_residue_attn_triton,
            "try_pair_bias_flash_attention",
            lambda *a, **kw: None,
        )
        expected = layer(a, None, z)

        monkeypatch.setattr(
            pair_bias_triton, "try_project_pair_bias", record(orig_proj)
        )
        monkeypatch.setattr(
            point_residue_attn_triton,
            "try_pair_bias_flash_attention",
            record(orig_attn),
        )
        actual = layer(a, None, z)
    assert calls == ["try_project_pair_bias", "try_pair_bias_flash_attention"]
    rel = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-12)
    assert rel.item() < 6e-3, f"rel_l2={rel.item():.3e}"
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.025)

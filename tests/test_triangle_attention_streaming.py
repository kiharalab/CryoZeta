import pytest
import torch

from cryozeta.openfold_local.model.triangular_attention import TriangleAttention


@pytest.mark.parametrize("starting", [False, True])
def test_triangle_streaming_cpu_pass2_exact(monkeypatch, starting):
    from cryozeta.kernels import triton_pair_bias

    layer = TriangleAttention(8, 4, 2, starting=starting).eval()
    pair = torch.randn(1, 13, 13, 8)
    mask = torch.rand(1, 13, 13) > 0.2
    rows_seen = []
    original = pair.clone()

    def native_projection(x, norm, linear):
        expected = original.squeeze(0)
        assert torch.equal(x, expected if starting else expected.transpose(0, 1))
        return linear(norm(x)).permute(2, 0, 1)

    monkeypatch.setattr(triton_pair_bias, "try_project_pair_bias", native_projection)
    with torch.no_grad():
        layer.mha.linear_o.weight.normal_(std=0.2)
        expected = pair + layer(pair, mask, chunk_size=4, inplace_safe=True)
        layer.use_triton_pair_bias = True
        fallback = layer.add_residual(
            pair.clone(), mask, chunk_size=4, inplace_safe=True
        )
        assert torch.equal(fallback, expected)
        hook = layer.layer_norm.register_forward_hook(
            lambda module, args, output: rows_seen.append(args[0].size(0))
        )
        assert layer._try_add_streamed_residual_(pair, mask, 4, False)
        hook.remove()
    assert rows_seen == [13, 4, 4, 4, 1]
    assert torch.equal(pair, expected)


@pytest.mark.parametrize("starting", [False, True])
def test_triangle_streaming_cuda(monkeypatch, starting):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.kernels import triton_pair_bias, triton_triangle

    torch.manual_seed(44)
    n = 259
    layer = TriangleAttention(128, 32, 4, starting=starting).cuda().eval()
    layer.mha.inference_triangle_backend = "triton"
    pair = torch.randn(n, n, 128, device="cuda", dtype=torch.bfloat16)
    mask = (torch.rand(n, n, device="cuda") > 0.2).T
    launches = []
    project = triton_pair_bias.try_project_pair_bias
    attention = triton_triangle.try_triangle

    def check_bias(x, norm, linear):
        actual = project(x, norm, linear)
        assert actual is not None
        reference = linear(norm(x)).permute(2, 0, 1)
        value = reference.float()
        up = torch.nextafter(reference, torch.full_like(reference, torch.inf)).float()
        down = torch.nextafter(
            reference, torch.full_like(reference, -torch.inf)
        ).float()
        delta = (actual.float() - value).abs()
        one_ulp = torch.maximum(up - value, value - down)
        beyond_one_ulp = (delta > one_ulp).float().mean().item()
        print(
            f"triangle bias: >1 ULP={beyond_one_ulp:.6%}, max_abs={delta.max().item():.6g}"
        )
        # The fused LN rounds before the bias projection. Rare rounding ties
        # can land on opposite sides of zero and span more than one output ULP.
        torch.testing.assert_close(actual, reference, rtol=0.008, atol=0.008)
        launches.append("bias")
        return actual

    def check_attention(q, k, v, biases):
        output = attention(q, k, v, biases)
        assert output is not None
        launches.append(q.size(0))
        return output

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.mha.linear_o.weight.normal_(std=0.04)
        layer.layer_norm.bias.fill_(2)
        layer.linear.weight.copy_(torch.eye(128, device="cuda")[:4])
        layer.mha.inference_triangle_backend = "default"
        native = pair + layer(pair, mask, chunk_size=256, inplace_safe=True)
        layer.mha.inference_triangle_backend = "triton"
        expected = pair + layer(pair, mask, chunk_size=256, inplace_safe=True)
        layer.use_triton_pair_bias = True
        monkeypatch.setattr(triton_pair_bias, "try_project_pair_bias", check_bias)
        monkeypatch.setattr(triton_triangle, "try_triangle", check_attention)
        actual = layer.add_residual(pair, mask, chunk_size=256, inplace_safe=True)
    assert actual is pair
    assert launches == ["bias", 256, 3]
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.008)
    delta = actual.float() - native.float()
    relative_l2 = (delta.norm() / native.float().norm()).item()
    print(
        f"streamed triangle vs PyTorch: max_abs={delta.abs().max().item():.6g}, rel_l2={relative_l2:.6g}"
    )
    assert relative_l2 < 0.01


@pytest.mark.parametrize("arch", [80, 86, 90, 120])
def test_triangle_bias_offline_compile(arch):
    from triton import compile
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from cryozeta.kernels.triton_pair_bias import _project_pair_bias

    n = 5250
    constants = {
        "NQ": n,
        "NK": n,
        "C": 128,
        "H": 4,
        "BATCH_STRIDE": 0,
        "QUERY_STRIDE": 128,
        "KEY_STRIDE": n * 128,
        "EPS": 1e-5,
        "TILES_PER_BATCH": (n * n + 31) // 32,
        "BLOCK_ROWS": 32,
        "BLOCK_HEADS": 16,
    }
    source = ASTSource(
        _project_pair_bias,
        signature={
            **dict.fromkeys(("X", "GAMMA", "BETA", "WEIGHT", "OUT"), "*bf16"),
            **dict.fromkeys(constants, "constexpr"),
        },
        constexprs=constants,
    )
    assert compile(source, target=GPUTarget("cuda", arch, 32)).asm["cubin"]

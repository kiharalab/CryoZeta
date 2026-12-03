import pytest
import torch

from cryozeta.openfold_local.model.triangular_attention import TriangleAttention


@pytest.mark.parametrize("starting", [False, True])
def test_triangle_add_residual_cpu_fallback_exact(starting):
    layer = TriangleAttention(8, 4, 2, starting=starting).eval()
    pair = torch.randn(1, 13, 13, 8)
    mask = torch.rand(1, 13, 13) > 0.2
    with torch.no_grad():
        layer.mha.linear_o.weight.normal_(std=0.2)
        expected = pair + layer(pair, mask, chunk_size=4, inplace_safe=True)
        actual = layer.add_residual(pair.clone(), mask, chunk_size=4, inplace_safe=True)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("arch", [80, 86, 90, 120])
def test_triangle_bias_offline_compile(arch):
    from triton import compile
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from cryozeta.kernels.pair_bias_triton import _project_pair_bias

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA SM80 or newer")
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("transposed_view", [False, True])
def test_triangle_fused_triton_add_residual_default(
    monkeypatch, starting, transposed_view
):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.kernels import point_residue_attn_triton as prat, triattn_triton

    torch.manual_seed(45)
    n = 131
    layer = TriangleAttention(128, 32, 4, starting=starting).cuda().eval()
    pair = torch.randn(n, n, 128, device="cuda", dtype=torch.bfloat16)
    mask = (torch.rand(n, n, device="cuda") > 0.2).to(torch.bfloat16)
    launches = []
    orig_fused = prat.try_triangle_attention_fused

    def spy(*args, **kwargs):
        launches.append(True)
        return orig_fused(*args, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.mha.linear_o.weight.normal_(std=0.04)
        # PyTorch reference: force both Triton entry points to decline.
        monkeypatch.setattr(prat, "try_triangle_attention_fused", lambda *a, **kw: None)
        monkeypatch.setattr(triattn_triton, "try_triangle", lambda *a, **kw: None)
        x_ref = pair.clone()
        x_ref_in = x_ref.transpose(-2, -3) if transposed_view else x_ref
        m_in = mask.transpose(-1, -2) if transposed_view else mask
        expected = layer.add_residual(x_ref_in, m_in, chunk_size=64, inplace_safe=True)
        if transposed_view:
            expected = expected.transpose(-2, -3)

        # Automatic Triton default (no manual backend flag required).
        monkeypatch.setattr(prat, "try_triangle_attention_fused", spy)
        x_act = pair.clone()
        x_act_in = x_act.transpose(-2, -3) if transposed_view else x_act
        version = x_act._version
        actual = layer.add_residual(x_act_in, m_in, chunk_size=64, inplace_safe=True)
        assert actual.data_ptr() == x_act.data_ptr()
        assert x_act._version == version + 1
        if transposed_view:
            actual = actual.transpose(-2, -3)

    assert launches == [True]
    delta = actual.float() - expected.float()
    assert (delta.norm() / expected.float().norm()).item() < 0.005
    assert delta.abs().max().item() < 0.0625

"""CUDA coverage of both point-residue updates through EMPairformerBlock."""

import pytest
import torch

from cryozeta.model.modules.empairformer import EMPairformerBlock


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("mask_dtype", [torch.bfloat16, torch.float32])
def test_empairformer_runs_both_fused_updates_in_order(monkeypatch, mask_dtype):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels import point_residue_triton as kernels

    torch.manual_seed(21)
    block = EMPairformerBlock(0, 128, 256, 128, 4, 8, 8, 128, 8, 4, 4, 2, 0, 1e9, 1e-5)
    block = block.cuda().eval()
    # Exercise the real caller while isolating the two point-residue updates.
    for name in ("pair_update_layer", "tri_mul_out", "tri_mul_in"):
        monkeypatch.setattr(getattr(block, name), "forward", lambda x, *args, **kw: x)
    zero = torch.zeros((1, 1, 1), device="cuda", dtype=torch.bfloat16)
    for name in (
        "residue_row_attn",
        "point_column_attn",
        "tri_att_start",
        "tri_att_end",
    ):
        monkeypatch.setattr(getattr(block, name), "forward", lambda *args, **kw: zero)
    monkeypatch.setattr(block.pair_transition, "add_residual", lambda x, **_: x)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    z, p, pz = rand(67, 67, 128), rand(65, 65, 128), rand(65, 67, 256)

    def stub_opm(expected_residual, transpose):
        def forward(values, *, residual):
            assert residual is expected_residual
            assert values.shape == (pz.transpose(0, 1) if transpose else pz).shape
            return residual

        return forward

    monkeypatch.setattr(block.outer_row_product_mean, "forward", stub_opm(z, False))
    monkeypatch.setattr(block.outter_column_product_mean, "forward", stub_opm(p, True))
    mask = (torch.rand(67, 67, device="cuda") > 0.2).to(mask_dtype)
    updates = (block.inter_update_outgoing, block.inter_update_incomming)
    launches = []
    orig = kernels.try_inter_multiplicative_update

    def spy(module, *args, **kwargs):
        launches.append((module.linear_z, module._outcomming))
        return orig(module, *args, **kwargs)

    monkeypatch.setattr(kernels, "try_inter_multiplicative_update", spy)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for module in updates:
            module.linear_z.weight.normal_(std=0.03)
            module.layer_norm_out.bias.normal_(std=0.1)
        monkeypatch.setattr(
            kernels, "try_inter_multiplicative_update", lambda *a, **kw: None
        )
        _, _, expected, _ = block(None, z, pz.clone(), p, mask, inplace_safe=True)
        monkeypatch.setattr(kernels, "try_inter_multiplicative_update", spy)
        actual_input = pz.clone()
        _, _, actual, _ = block(None, z, actual_input, p, mask, inplace_safe=True)
        assert actual.data_ptr() == actual_input.data_ptr()
        assert launches == [
            (block.inter_update_outgoing.linear_z, True),
            (block.inter_update_incomming.linear_z, False),
        ]
        delta = actual.float() - expected.float()
        assert (delta.norm() / expected.float().norm()).item() < 0.001
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.016)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_point_residue_transition_preserves_chunked_reference(input_dtype):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.model.modules.em_module import PointResidueTransition

    torch.manual_seed(22)
    layer = PointResidueTransition(256, 4).cuda().eval()
    x = torch.randn((17, 67, 256), device="cuda", dtype=input_dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.linear_2.weight.normal_(std=0.02)
        expected = x.clone().add_(layer(x, chunk_size=4))
        actual = layer.add_residual(x, chunk_size=4, inplace_safe=True)
    assert actual.data_ptr() == x.data_ptr()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("outgoing", [False, True])
def test_intermul_gated_pair_reduction_preserves_pointwise_gate(outgoing):
    """Preserve original reduce_gated_pair pointwise rtol=0.008, atol=0.002 gate and test fused stage."""
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels import point_residue_triton as kernels
    from cryozeta.model.modules.em_module import InterMultiplicativeUpdate

    torch.manual_seed(29)
    values = torch.randn(67, 67, 128, device="cuda", dtype=torch.bfloat16)
    gates = torch.sigmoid(torch.randn(67, 67, 128, device="cuda", dtype=torch.bfloat16))
    equation = "ijk->ik" if outgoing else "ijk->jk"
    expected_reduce = torch.einsum(equation, [values * gates])
    actual_reduce = kernels.reduce_gated_pair(values, gates, outgoing=outgoing)
    torch.testing.assert_close(actual_reduce, expected_reduce, rtol=0.008, atol=0.002)

    # Also verify fused projection+gate+reduction stage against unmodified PyTorch.
    mod = (
        InterMultiplicativeUpdate(128, 128, 128, 256, _outcomming=outgoing)
        .cuda()
        .eval()
    )
    z = torch.randn(67, 67, 128, device="cuda", dtype=torch.bfloat16)
    mask = (torch.rand(67, 67, device="cuda") > 0.2).to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        mod.linear_r_p.weight.normal_(std=128**-0.5)
        mod.linear_r_g.weight.normal_(std=0.02)
        rv = mask[..., None] * mod.linear_r_p(mod.layer_norm_in_r(z))
        rg = mod.sigmoid(mod.linear_r_g(rv))
        exp_vec = torch.einsum(equation, [rv * rg])
        act_vec = torch.empty((67, 128), device="cuda", dtype=torch.bfloat16)
        kernels._fused_project_gate_reduce[(67,)](
            z,
            mask,
            mod.layer_norm_in_r.weight,
            mod.layer_norm_in_r.bias,
            mod.linear_r_p.weight.to(torch.bfloat16).contiguous(),
            mod.linear_r_p.bias.to(torch.bfloat16).contiguous(),
            mod.linear_r_g.weight.to(torch.bfloat16).contiguous(),
            mod.linear_r_g.bias.to(torch.bfloat16).contiguous(),
            act_vec,
            67,
            z.stride(0),
            z.stride(1),
            mask.stride(0),
            mask.stride(1),
            mod.layer_norm_in_r.eps,
            CIN=128,
            CIN_P2=128,
            CH=128,
            CH_P2=128,
            BLOCK_J=64,
            OUTGOING=outgoing,
            HAS_MASK=True,
            MASK_FP32=False,
            LN_BF16_AFFINE=True,
            HAS_BP=True,
            HAS_BG=True,
            DOT_BF16=True,
            PRECISION="ieee",
            num_warps=4,
            num_stages=1,
        )
    rel_l2 = (act_vec.float() - exp_vec.float()).norm() / exp_vec.float().norm()
    assert rel_l2.item() < 5e-4, f"rel_l2={rel_l2.item():.3e}"

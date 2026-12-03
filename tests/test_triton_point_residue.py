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
    reductions = []
    fused = kernels.add_point_residue_update
    reduce = kernels.reduce_gated_pair

    def reduce_pair(values, gates, *, outgoing):
        reductions.append(outgoing)
        equation = "ijk->ik" if outgoing else "ijk->jk"
        expected = torch.einsum(equation, [values * gates])
        result = reduce(values, gates, outgoing=outgoing)
        torch.testing.assert_close(result, expected, rtol=0.008, atol=0.002)
        return result

    monkeypatch.setattr(kernels, "reduce_gated_pair", reduce_pair)

    def update(left, right, norm, linear, residual):
        launches.append(linear)
        return fused(left, right, norm, linear, residual)

    monkeypatch.setattr(kernels, "add_point_residue_update", update)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for module in updates:
            module.linear_z.weight.normal_(std=0.03)
            module.layer_norm_out.bias.normal_(std=0.1)
        _, _, expected, _ = block(None, z, pz.clone(), p, mask, inplace_safe=True)
        for module in updates:
            module.use_triton_output = True
        actual_input = pz.clone()
        _, _, actual, _ = block(None, z, actual_input, p, mask, inplace_safe=True)
        assert actual.data_ptr() == actual_input.data_ptr()
        assert launches == [module.linear_z for module in updates]
        assert reductions == [True, True, False, False]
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

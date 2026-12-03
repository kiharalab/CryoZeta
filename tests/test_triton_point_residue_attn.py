"""CUDA dispatch, parity, and fallback coverage for point-residue pair-biased attention."""

import pytest
import torch

from cryozeta.model.modules.em_module import (
    PointColumnAttentionWithPairBias,
    ResidueRowAttentionWithPairBias,
)


def _sm80_or_newer():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


@pytest.mark.skipif(not _sm80_or_newer(), reason="Requires CUDA SM80 or newer")
@pytest.mark.parametrize("kind", ["row", "col"])
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_point_residue_attention_default_triton_bf16_ragged(
    monkeypatch, kind, with_mask, inplace
):
    from cryozeta.kernels import point_residue_attn_triton as prat

    torch.manual_seed(41)
    P, N, C_pz, C_pair, C_h, H = 37, 43, 64, 32, 16, 4
    if kind == "row":
        mod = ResidueRowAttentionWithPairBias(C_pz, C_pair, C_h, H).cuda().eval()
        mha = mod.mha
        pair = torch.randn(N, N, C_pair, device="cuda", dtype=torch.bfloat16)
    else:
        mod = PointColumnAttentionWithPairBias(C_pz, C_pair, C_h, H).cuda().eval()
        mha = mod.column_att.mha
        pair = torch.randn(P, P, C_pair, device="cuda", dtype=torch.bfloat16)

    pz = torch.randn(P, N, C_pz, device="cuda", dtype=torch.bfloat16)
    mask = (
        (torch.rand(P, N, device="cuda") > 0.2).to(torch.bfloat16)
        if with_mask
        else None
    )

    launches = []
    orig = prat.try_pair_biased_msa_attention

    def spy(*args, **kwargs):
        launches.append(True)
        return orig(*args, **kwargs)

    monkeypatch.setattr(prat, "try_pair_biased_msa_attention", spy)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        mha.linear_o.weight.normal_(std=0.05)
        mha.linear_o.bias.normal_(std=0.02)
        mha.linear_g.weight.normal_(std=0.05)

        prev_reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            mod.use_triton = False
            if inplace:
                expected = mod.add_residual(
                    pz.clone(), pair, mask=mask, chunk_size=16, inplace_safe=True
                )
            else:
                expected = mod(pz, pair, mask=mask, chunk_size=16)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                prev_reduced
            )

        mod.use_triton = True
        if inplace:
            actual_in = pz.clone()
            version = actual_in._version
            actual = mod.add_residual(
                actual_in, pair, mask=mask, chunk_size=16, inplace_safe=True
            )
            assert actual is actual_in
            assert actual_in._version == version + 1
        else:
            actual = mod(pz, pair, mask=mask, chunk_size=16)

    assert launches == [True]
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    delta = actual.float() - expected.float()
    rel_l2 = (delta.norm() / expected.float().norm()).item()
    if with_mask and not inplace:
        # Masked PyTorch falls back to BF16-rounded _attention logits whereas
        # Triton keeps FP32 logits (matching SDPA). Verify against FP32 truth.
        with torch.no_grad():
            mod.use_triton = False
            gt_fp32 = mod(
                pz.float(),
                pair.float(),
                mask=mask.float(),
                chunk_size=16,
            )
            mod.use_triton = True
        triton_err = (actual.float() - gt_fp32).norm() / gt_fp32.norm()
        pytorch_err = (expected.float() - gt_fp32).norm() / gt_fp32.norm()
        assert triton_err <= pytorch_err
        assert rel_l2 < 0.008
    else:
        assert rel_l2 < 0.002
    assert delta.abs().max().item() < 0.032


@pytest.mark.skipif(not _sm80_or_newer(), reason="Requires CUDA SM80 or newer")
@pytest.mark.parametrize("kind", ["row", "col"])
def test_point_residue_attention_fp32_parity(kind):
    torch.manual_seed(42)
    P, N, C_pz, C_pair, C_h, H = 19, 23, 32, 32, 16, 2
    if kind == "row":
        mod = ResidueRowAttentionWithPairBias(C_pz, C_pair, C_h, H).cuda().eval()
        mha = mod.mha
        pair = torch.randn(N, N, C_pair, device="cuda", dtype=torch.float32)
    else:
        mod = PointColumnAttentionWithPairBias(C_pz, C_pair, C_h, H).cuda().eval()
        mha = mod.column_att.mha
        pair = torch.randn(P, P, C_pair, device="cuda", dtype=torch.float32)
    pz = torch.randn(P, N, C_pz, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        mha.linear_o.weight.normal_(std=0.05)
        mod.use_triton = False
        expected = mod.add_residual(pz.clone(), pair, inplace_safe=True)
        mod.use_triton = True
        actual = mod.add_residual(pz.clone(), pair, inplace_safe=True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kind", ["row", "col"])
def test_point_residue_attention_cpu_and_grad_fallback(kind):
    torch.manual_seed(43)
    P, N, C_pz, C_pair, C_h, H = 5, 7, 16, 8, 4, 2
    if kind == "row":
        mod = ResidueRowAttentionWithPairBias(C_pz, C_pair, C_h, H)
        pair = torch.randn(N, N, C_pair, requires_grad=True)
        mha = mod.mha
    else:
        mod = PointColumnAttentionWithPairBias(C_pz, C_pair, C_h, H)
        pair = torch.randn(P, P, C_pair, requires_grad=True)
        mha = mod.column_att.mha
    with torch.no_grad():
        mha.linear_o.weight.normal_(std=0.1)
    pz = torch.randn(P, N, C_pz, requires_grad=True)
    out = mod.add_residual(pz, pair, inplace_safe=False)
    out.square().mean().backward()
    assert pz.grad is not None and pair.grad is not None

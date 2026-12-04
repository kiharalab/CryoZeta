"""CUDA coverage for weighted averaging through the MSA block."""

import pytest
import torch

from cryozeta.model.modules.empairformer import MSABlock


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("autocast", [False, True])
def test_msa_block_runs_triton_weighted_averaging(monkeypatch, autocast):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels import msa_weighted_averaging_triton as kernels

    torch.manual_seed(33)
    block = MSABlock().cuda().eval()
    if not autocast:
        block.bfloat16()

    # Leave the caller and its MSA residual intact, isolating weighted averaging.
    def zero_opm(m, *, residual=None):
        return 0 if residual is None else residual

    monkeypatch.setattr(block.outer_product_mean_msa, "forward", zero_opm)
    monkeypatch.setattr(block.msa_stack.transition_m, "forward", lambda *args: 0)
    monkeypatch.setattr(block.pair_stack, "forward", lambda **kw: (None, kw["z"]))

    m = torch.randn(13, 261, 64, device="cuda", dtype=torch.bfloat16)
    z = torch.randn(261, 261, 128, device="cuda", dtype=torch.bfloat16)
    avg = block.msa_stack.msa_pair_weighted_averaging
    launches = []
    fused = kernels.msa_pair_weighted_averaging

    def averaging(*args):
        launches.append(True)
        return fused(*args)

    monkeypatch.setattr(kernels, "msa_pair_weighted_averaging", averaging)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast),
    ):
        avg.layernorm_z.bias.normal_(std=0.1)
        avg.layernorm_m.bias.normal_(std=0.1)
        expected, _ = block(m, z, None, inplace_safe=True)
        avg.use_triton = True
        actual, _ = block(m, z, None, inplace_safe=True)
        assert launches == [True]
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.002)

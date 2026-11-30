"""CUDA parity and aliasing checks for Triton residue pair recycling."""

import pytest
import torch

from cryozeta.model.modules.primitives import LinearNoBias
from cryozeta.openfold_local.model.primitives import LayerNorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16 Triton")
@pytest.mark.parametrize("previous", ["zeros", "disposable", "alias"])
def test_recycle_preserves_affine_rounding_and_init(previous):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA BF16 tensor cores")
    from cryozeta.kernels.triton_pair_recycling import recycle_pair

    torch.manual_seed(33)
    norm = LayerNorm(128).cuda().eval()
    projection = LinearNoBias(128, 128).cuda().eval()
    init = torch.randn(97, 97, 128, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        norm.bias.normal_(std=0.1)
        norm.weight.normal_(mean=1, std=0.1)
        original = init.clone()
        if previous == "zeros":
            z = None
        elif previous == "alias":
            z = init.view_as(init)
        else:
            z = torch.randn_like(init)
        expected = init + projection(norm(torch.zeros_like(init) if z is None else z))
        actual = recycle_pair(init, z, norm, projection)
        assert (actual is z) == (previous == "disposable")
        assert torch.equal(init, original)
        assert not torch.equal(actual, init)
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.004)

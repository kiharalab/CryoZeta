import pytest
import torch
import torch.nn.functional as F

from cryozeta.model.modules.empairformer import MSABlock
from cryozeta.model.modules.opm import opm_chunked_reference


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scalar_norm", [True, False])
def test_opm_chunked_residual_exact(device, dtype, scalar_norm):
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("Requires CUDA SM80 or newer")
    torch.manual_seed(4)
    a = torch.randn(2, 5, 7, 3, dtype=dtype, device=device)
    b = torch.randn(1, 9, 7, 3, dtype=dtype, device=device)
    weight = torch.randn(4, 9, dtype=dtype, device=device)
    bias = torch.randn(4, dtype=dtype, device=device)
    norm = a.new_full((), 7) if scalar_norm else torch.rand(1, 5, 9, device=device) + 1
    residual = torch.randn(5, 2, 9, 4, dtype=dtype, device=device).transpose(0, 1)
    update = torch.empty_like(residual, memory_format=torch.contiguous_format)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"),
    ):
        for first in range(0, 5, 2):
            tile = slice(first, first + 2)
            outer = torch.einsum("...csh,...nsk->...cnhk", a[..., tile, :, :], b)
            update[..., tile, :, :] = F.linear(outer.flatten(-2), weight, bias)
        update.div_(norm.unsqueeze(-1))
        expected = residual + update
        actual = opm_chunked_reference(a, b, weight, bias, norm, 2, residual=residual)
    assert actual is residual
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_msa_opm_residual_exact(device, monkeypatch):
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("Requires CUDA SM80 or newer")
    block = MSABlock(c_m=8, c_z=16, c_hidden=4, is_last_block=True).eval().to(device)
    # Inspect z as it enters the pair stack, independently of TriMul/TriAtt.
    monkeypatch.setattr(block.pair_stack, "forward", lambda *, z, **kwargs: (None, z))
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    m = torch.randn(13, 23, 8, device=device, dtype=dtype)
    z = torch.randn(23, 23, 16, device=device, dtype=dtype)
    with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
        block.outer_product_mean_msa.linear_out.weight.normal_()
        expected = z + block.outer_product_mean_msa(m)
        _, actual = block(m, z, None, inplace_safe=True)
    assert actual is z
    assert torch.equal(actual, expected)

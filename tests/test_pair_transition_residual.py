import pytest
import torch
import torch.nn.functional as F

from cryozeta.model.modules.primitives import Transition


def _native_update(layer, x, chunks):
    flat = x.reshape(-1, x.shape[-1])
    update = torch.empty_like(flat)
    first = 0
    for rows in flat.chunk(chunks, dim=0):
        norm = layer.layernorm1(rows)
        left = F.silu(layer.linear_no_bias_a(norm), inplace=True)
        right = layer.linear_no_bias_b(norm)
        del norm
        right.mul_(left)
        del left
        update[first : first + rows.size(0)] = layer.linear_no_bias(right)
        del right
        first += rows.size(0)
    return update.reshape_as(x)


@pytest.mark.parametrize("length", [73, 3201, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pair_transition_cpu_exact(length, dtype):
    layer = Transition(16, 4).eval()
    x = torch.randn(3, length, 16, dtype=dtype)
    with torch.no_grad():
        layer.linear_no_bias.weight.normal_(std=0.1)
        layer.to(dtype)
        expected = x + _native_update(layer, x, 1 if length < 3200 else 8)
        version = x._version
        actual = layer.add_residual(x, inplace_safe=True)
    assert actual is x
    assert x._version > version
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("length", [319, 3201, 4096])
@pytest.mark.parametrize("activation_dtype", [torch.bfloat16, torch.float32])
def test_pair_transition_cuda_exact(length, activation_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    torch.manual_seed(17)
    layer = Transition(128, 4).cuda().eval()
    x = torch.randn(3, length, 128, dtype=activation_dtype, device="cuda")
    shapes = []
    hook = layer.linear_no_bias_a.register_forward_pre_hook(
        lambda module, args: shapes.append(args[0].shape)
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        layer.linear_no_bias.weight.normal_(std=0.04)
        expected = x + _native_update(layer, x, 1 if length < 3200 else 8)
        reference_shapes, shapes = shapes, []
        actual = layer.add_residual(x, inplace_safe=True)
    hook.remove()
    assert shapes == reference_shapes
    assert actual is x
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_pair_transition_cuda_full_pair_exact():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Requires 12 GiB free for the full-size PyTorch reference")
    torch.manual_seed(96)
    layer = Transition(128, 4).cuda().eval()
    x = torch.randn(1980, 1980, 128, device="cuda", dtype=torch.bfloat16)
    rows = []
    hook = layer.linear_no_bias_a.register_forward_pre_hook(
        lambda module, args: rows.append(args[0].size(0))
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=x.dtype):
        layer.linear_no_bias.weight.normal_(std=0.04)
        # Preserve the already qualified native schedule of the base commit.
        expected = x + layer(x)
        reference_rows, rows = rows, []
        actual = layer.add_residual(x, inplace_safe=True)
    hook.remove()
    print(f"full-pair Transition GEMM rows={rows}")
    assert actual is x
    assert rows == reference_rows
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

from contextlib import nullcontext

import pytest
import torch

from cryozeta.model.modules.em_module import transpose_pair_inference
from cryozeta.model.modules.empairformer import EMPairformerBlock
from cryozeta.openfold_local.model.triangular_attention import TriangleAttention


def test_transpose_cpu_fallback():
    x = torch.arange(5 * 5 * 3).reshape(5, 5, 3).float()
    original = x.clone()
    actual = transpose_pair_inference(x)
    assert torch.equal(actual, original.transpose(-2, -3))
    assert actual.is_contiguous()
    assert torch.equal(x, original)


@pytest.mark.parametrize("capability", [(7, 5), (8, 0)])
def test_transpose_dispatch_and_partial_write_error(monkeypatch, capability):
    from cryozeta.kernels import inplace_transpose_triton as kernels

    x = torch.randn(11, 11, 4)
    original = x.clone()
    version = x._version

    class FailingLaunch:
        def __getitem__(self, grid):
            assert grid == (4, 1, 1)
            return self.launch

        def launch(self, tensor, *_):
            # Emulate a device write that bypasses the PyTorch version counter.
            tensor.data[0, 1, 0] = 123
            raise RuntimeError("failed after writing")

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(kernels, "_transpose_square", FailingLaunch())
    with torch.no_grad():
        if capability[0] >= 8:
            with pytest.raises(RuntimeError, match="failed after writing"):
                transpose_pair_inference(x)
            assert x[0, 1, 0] == 123
            assert x._version == version + 1
        else:
            assert torch.equal(transpose_pair_inference(x), original.transpose(0, 1))
            assert x._version == version


@pytest.mark.parametrize("shape", [(1, 1, 3), (33, 33, 128), (2, 19, 19, 37)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_transpose_cuda_exact_alias(shape, dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    x = torch.randn(shape, device="cuda", dtype=dtype)
    expected = x.transpose(-2, -3).contiguous().clone()
    alias = x.view_as(x)
    version = alias._version
    with torch.no_grad():
        actual = transpose_pair_inference(x)
    assert actual is x
    assert torch.equal(alias.view(torch.uint8), expected.view(torch.uint8))
    assert alias._version == version + (shape[-2] > 1)


def test_transpose_cuda_large_offsets():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    n = 4097
    x = torch.zeros((n, n, 128), device="cuda", dtype=torch.bfloat16)
    rows = [n - 1, n - 2, n - 1, 0]
    cols = [n - 2, n - 1, 0, n - 1]
    x[rows, cols, 127] = torch.tensor([1, 2, 3, 4], device=x.device, dtype=x.dtype)
    expected = x.transpose(0, 1)[rows, cols, 127]
    with torch.no_grad():
        assert transpose_pair_inference(x) is x
    assert torch.equal(x[rows, cols, 127], expected)


def test_empairformer_cuda_keeps_ending_attention_view(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    torch.manual_seed(89)
    block = (
        EMPairformerBlock(
            0, 128, 256, 128, 16, 32, 32, 128, 32, 8, 4, 4, 0.25, 1e9, 1e-8
        )
        .cuda()
        .eval()
    )
    n, points = 43, 13
    z = torch.randn(n, n, 128, device="cuda", dtype=torch.bfloat16)
    p = torch.randn(points, points, 128, device="cuda", dtype=z.dtype)
    pz = torch.randn(points, n, 256, device="cuda", dtype=z.dtype)
    mask = torch.rand(n, n, device="cuda") > 0.2
    reference_end = block.tri_att_end.add_residual
    seen = []

    def check_layout(pair, **kwargs):
        assert pair.stride() == (128, n * 128, 1)
        seen.append(pair.data_ptr())
        return reference_end(pair, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=z.dtype):
        block.tri_att_end.mha.linear_o.weight.normal_(std=0.02)
        monkeypatch.setattr(block.tri_att_end, "add_residual", check_layout)
        block(None, z, pz, p, mask, chunk_size=32, inplace_safe=True)
    assert seen


@pytest.mark.parametrize("use_triton", [False, True])
def test_transpose_cuda_downstream_layout(monkeypatch, use_triton):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA SM80 or newer")
    from cryozeta.kernels import triattn_triton

    torch.manual_seed(83)
    n = 259
    z = torch.randn(n, n, 128, device="cuda", dtype=torch.bfloat16)
    mask = torch.rand(n, n, device="cuda") > 0.2
    layer = TriangleAttention(128, 32, 4).cuda().eval()
    if not use_triton:
        monkeypatch.setattr(triattn_triton, "try_triangle", lambda *a, **kw: None)
    backend = "triton" if use_triton else "pytorch"
    with torch.no_grad(), torch.autocast("cuda", dtype=z.dtype):
        layer.mha.linear_o.weight.normal_(std=0.02)
        view = z.transpose(0, 1)
        dense = view.contiguous()
        physical = transpose_pair_inference(z.clone())
        assert physical.stride() == dense.stride()
        normalized = layer.layer_norm(dense)
        expected = layer(dense, mask, chunk_size=96, inplace_safe=True)
        actual = layer(physical, mask, chunk_size=96, inplace_safe=True)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        from_view = layer(view, mask, chunk_size=96, inplace_safe=True)
        padded = torch.empty(
            (*normalized.shape[:-1], 136), device=z.device, dtype=z.dtype
        )[..., :128]
        padded.copy_(normalized)
        matrix = normalized.flatten(0, 1)
        padded_matrix = padded.flatten(0, 1)
        column_major = matrix.T.contiguous().T
        for strided in (padded_matrix, column_major):
            assert strided.stride() != matrix.stride()
            assert torch.equal(strided, matrix)
        dense_q = layer.mha.linear_q(matrix)
        for name, out, ref in (
            ("triangle output", from_view, expected),
            ("row-padded Q GEMM", layer.mha.linear_q(padded_matrix), dense_q),
            ("column-major Q GEMM", layer.mha.linear_q(column_major), dense_q),
        ):
            different = (out.view(torch.int16) != ref.view(torch.int16)).float().mean()
            delta = (out.float() - ref.float()).abs().max()
            print(
                f"{backend} {name}: mismatch={different.item():.6%}, max_abs={delta.item():.6g}"
            )


@pytest.mark.parametrize("arch", [80, 86, 90, 120])
def test_transpose_offline_compile(arch):
    from triton import compile
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from cryozeta.kernels.inplace_transpose_triton import _transpose_square

    source = ASTSource(
        _transpose_square,
        signature={
            "pair": "*bf16",
            "n": "i32",
            "CHANNELS": "constexpr",
            "TILE": "constexpr",
            "C": "constexpr",
        },
        constexprs={"CHANNELS": 128, "TILE": 8, "C": 32},
    )
    compiled = compile(source, target=GPUTarget("cuda", arch, 32))
    assert compiled.asm["cubin"]

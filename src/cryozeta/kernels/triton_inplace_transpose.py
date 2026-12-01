"""Storage-preserving transpose for a dense batch of square pair tensors."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def _transpose_square(
    pair, n, CHANNELS: tl.constexpr, TILE: tl.constexpr, C: tl.constexpr
):
    tiles = tl.cdiv(n, TILE)
    tile_row = tl.program_id(0) // tiles
    tile_col = tl.program_id(0) % tiles
    if tile_row <= tile_col:
        i = tile_row * TILE + tl.arange(0, TILE)
        j = tile_col * TILE + tl.arange(0, TILE)
        c = tl.program_id(1) * C + tl.arange(0, C)
        base = tl.program_id(2).to(tl.int64) * n * n * CHANNELS
        ij = (i[:, None].to(tl.int64) * n + j[None, :]) * CHANNELS
        ji = (j[None, :].to(tl.int64) * n + i[:, None]) * CHANNELS
        valid = (i[:, None] < n) & (j[None, :] < n) & (i[:, None] < j[None, :])
        valid = valid[:, :, None] & (c[None, None, :] < CHANNELS)
        first = pair + base + ij[:, :, None] + c[None, None, :]
        second = pair + base + ji[:, :, None] + c[None, None, :]
        a = tl.load(first, valid, 0)
        b = tl.load(second, valid, 0)
        tl.store(first, b, valid)
        tl.store(second, a, valid)


def try_transpose_pair_(pair: torch.Tensor) -> bool:
    """Return false before launch for unsupported layouts or execution modes."""
    if (
        pair.ndim < 3
        or pair.shape[-3] != pair.shape[-2]
        or not pair.is_cuda
        or pair.dtype not in (torch.bfloat16, torch.float32)
        or not pair.is_contiguous()
        or (pair.is_inference() and not torch.is_inference_mode_enabled())
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.cuda.get_device_capability(pair.device)[0] < 8
    ):
        return False
    n, _, channels = pair.shape[-3:]
    if n <= 1 or pair.numel() == 0:
        return True
    tile, channel_tile = 8, 32
    batch = pair.numel() // (n * n * channels)
    grid = (triton.cdiv(n, tile) ** 2, triton.cdiv(channels, channel_tile), batch)
    if grid[0] >= 2**31 or max(grid[1:]) > 65535:
        return False
    with torch.cuda.device(pair.device):
        try:
            _transpose_square[grid](pair, n, channels, tile, channel_tile)
        finally:
            # A failing launch can have written data. Never fall back after launch.
            torch.autograd.graph.increment_version(pair)
    return True

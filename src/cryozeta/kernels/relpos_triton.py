"""Direct projection of relative-position bins for eager CUDA inference."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # Triton ships with supported CUDA torch builds.
    triton = None
    tl = None


if triton is not None:

    @triton.jit(do_not_specialize=["first_row", "rows", "tokens"])
    def _relpos_kernel(
        Asym,
        Residue,
        Entity,
        Sym,
        Token,
        Weight,
        Out,
        first_row,
        rows,
        tokens,
        R: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        BM: tl.constexpr,
        BC: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        pair = row + first_row
        batch = pair // (tokens.to(tl.int64) * tokens) * tokens
        i = batch + pair // tokens % tokens
        j = batch + pair % tokens
        valid = row < rows
        same_chain = tl.load(Asym + i, valid, 0) == tl.load(Asym + j, valid, 0)
        ri = tl.load(Residue + i, valid, 0)
        rj = tl.load(Residue + j, valid, 0)
        same_entity = tl.load(Entity + i, valid, 0) == tl.load(Entity + j, valid, 0)
        dt = tl.load(Token + i, valid, 0) - tl.load(Token + j, valid, 0)
        ds = tl.load(Sym + i, valid, 0) - tl.load(Sym + j, valid, 0)
        r = tl.where(
            same_chain, tl.minimum(tl.maximum(ri - rj + R, 0), 2 * R), 2 * R + 1
        )
        t = tl.where(
            same_chain & (ri == rj), tl.minimum(tl.maximum(dt + R, 0), 2 * R), 2 * R + 1
        )
        s = tl.where(same_entity, tl.minimum(tl.maximum(ds + S, 0), 2 * S), 2 * S + 1)
        rel_bins: tl.constexpr = 2 * (R + 1)
        c = tl.arange(0, BC)
        mask = valid[:, None] & (c[None, :] < C)
        w = Weight + c[None, :]
        rp = tl.load(w + r[:, None] * C, mask, 0).to(tl.float32)
        tp = tl.load(w + (t[:, None] + rel_bins) * C, mask, 0).to(tl.float32)
        ep = tl.load(w + 2 * rel_bins * C, mask & same_entity[:, None], 0).to(
            tl.float32
        )
        sp = tl.load(w + (s[:, None] + 2 * rel_bins + 1) * C, mask, 0).to(tl.float32)
        tl.store(Out + row[:, None] * C + c[None, :], rp + tp + ep + sp, mask)


def relpos_dtype(
    features: tuple[torch.Tensor, ...], weight: torch.Tensor
) -> torch.dtype | None:
    """Return the dense projection's dtype if the indexed path supports these inputs."""
    shape = features[0].shape
    if (
        triton is None
        or not weight.is_cuda
        or weight.dtype != torch.float32
        or not shape
        or features[0].numel() == 0
        or not 0 < weight.shape[0] <= 256
        or torch.version.cuda is None
        or torch.cuda.get_device_capability(weight.device) < (8, 0)
        or any(
            f.device != weight.device
            or f.shape != shape
            or f.dtype not in (torch.int32, torch.int64)
            or not f.is_contiguous()
            for f in features
        )
    ):
        return None
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        return dtype if dtype in (torch.bfloat16, torch.float16) else None
    return torch.float32


def pack_relpos_weight(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Match linear autocast, then place all output channels of each bin together.
    return weight.T.to(dtype=dtype, memory_format=torch.contiguous_format).contiguous()


def project_relpos(
    features: tuple[torch.Tensor, ...],
    packed_weight: torch.Tensor,
    r_max: int,
    s_max: int,
    out: torch.Tensor,
    first_row: int = 0,
) -> None:
    tokens = features[0].shape[-1]
    channels = packed_weight.shape[1]
    rows = out.numel() // channels
    with torch.cuda.device(out.device):
        _relpos_kernel[(triton.cdiv(rows, 16),)](
            *features,
            packed_weight,
            out,
            first_row,
            rows,
            tokens,
            r_max,
            s_max,
            channels,
            16,
            triton.next_power_of_2(channels),
        )

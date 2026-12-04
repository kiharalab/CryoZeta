"""Query-tiled CUDA MSA pair weighted averaging with full-key reductions."""

import torch
import triton
import triton.language as tl

from cryozeta.kernels.pair_projection_triton import layer_norm, project


@triton.jit
def _load_normalized(x, scale, bias, row, valid, eps, WIDTH: tl.constexpr):
    channels = tl.arange(0, WIDTH)
    values = tl.load(x + row[:, None] * WIDTH + channels[None, :], valid[:, None], 0)
    scale = tl.load(scale + channels).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(bias + channels).to(tl.bfloat16).to(tl.float32)
    return layer_norm(values.to(tl.float32), scale, bias, eps, WIDTH)


@triton.jit(do_not_specialize=["rows", "n_tokens", "value_width"])
def _project_values(m, ln_w, ln_b, weight, out, rows, n_tokens, value_width, eps):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    normalized = _load_normalized(m, ln_w, ln_b, row, row < rows, eps, 64)
    values, c = project(normalized, weight, 64, 64)
    # Store in [head, key, msa * channel] order for the weighted GEMM.
    offsets = (
        (c[None, :] // 8).to(tl.int64) * n_tokens + (row % n_tokens)[:, None]
    ) * value_width
    offsets += (row // n_tokens)[:, None] * 8 + c[None, :] % 8
    tl.store(out + offsets, values, row[:, None] < rows)


@triton.jit(do_not_specialize=["n_tokens", "start", "query_count", "capacity"])
def _project_pair_bias(
    z, ln_w, ln_b, weight, w, n_tokens, start, query_count, capacity, eps
):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    valid = row < query_count * n_tokens
    pair_row = start.to(tl.int64) * n_tokens + row
    normalized = _load_normalized(z, ln_w, ln_b, pair_row, valid, eps, 128)
    bias, h = project(normalized, weight, 128, 8)
    dest = w + h[None, :].to(tl.int64) * capacity * n_tokens + row[:, None]
    tl.store(dest, bias, valid[:, None] & (h[None, :] < 8))


@triton.jit(do_not_specialize=["n_tokens", "capacity"])
def _softmax_keys(w, n_tokens, capacity, BLOCK: tl.constexpr):
    query = tl.program_id(0)
    head = tl.program_id(1)
    keys = tl.arange(0, BLOCK)
    addr = w + (head.to(tl.int64) * capacity + query) * n_tokens + keys
    logits = tl.load(addr, keys < n_tokens, float("-inf")).to(tl.float32)
    prob = tl.exp(logits - tl.max(logits, axis=0))
    tl.store(addr, prob / tl.sum(prob, axis=0), keys < n_tokens)


@triton.jit(do_not_specialize=["n_tokens", "value_width", "query_count", "capacity"])
def _weighted_values(w, v, out, n_tokens, value_width, query_count, capacity):
    query = tl.program_id(0) * 32 + tl.arange(0, 32)
    channels = tl.program_id(1).to(tl.int64) * 64 + tl.arange(0, 64)
    head = tl.program_id(2).to(tl.int64)
    wk = (head * capacity + query) * n_tokens
    vk = head * n_tokens
    keys = tl.arange(0, 64)
    acc = tl.zeros((32, 64), tl.float32)
    for block in range(tl.cdiv(n_tokens, 64)):
        key = block * 64 + keys
        prob = tl.load(
            w + wk[:, None] + key[None, :],
            (query[:, None] < query_count) & (key[None, :] < n_tokens),
            0,
        )
        values = tl.load(
            v + (vk + key)[:, None] * value_width + channels[None, :],
            (key[:, None] < n_tokens) & (channels[None, :] < value_width),
            0,
        )
        acc = tl.dot(prob, values, acc)
    tl.store(
        out + (head * capacity + query)[:, None] * value_width + channels[None, :],
        acc,
        (query[:, None] < query_count) & (channels[None, :] < value_width),
    )


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "start",
        "query_count",
        "rows",
        "capacity",
        "value_width",
    ]
)
def _gate_and_project(
    m,
    ln_w,
    ln_b,
    gate_weight,
    out_weight,
    wv,
    out,
    n_tokens,
    start,
    query_count,
    rows,
    capacity,
    value_width,
    eps,
):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    msa = row // query_count
    query = row % query_count
    msa_row = msa * n_tokens + query + start
    valid = row < rows
    normalized = _load_normalized(m, ln_w, ln_b, msa_row, valid, eps, 64)
    gate, c = project(normalized, gate_weight, 64, 64)
    gate = tl.sigmoid(gate.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    offsets = ((c[None, :] // 8).to(tl.int64) * capacity + query[:, None]) * value_width
    offsets += msa[:, None] * 8 + c[None, :] % 8
    avg = tl.load(wv + offsets, valid[:, None], 0)
    gated = gate.to(tl.float32) * avg.to(tl.float32)
    result, channel = project(gated, out_weight, 64, 64)
    tl.store(out + msa_row[:, None] * 64 + channel[None, :], result, valid[:, None])


def msa_pair_weighted_averaging(
    m: torch.Tensor, z: torch.Tensor, module
) -> torch.Tensor:
    """Fuse both affine stages and bound softmax/GEMM scratch by query tiles."""
    n_msa, n_tokens, _ = m.shape
    value_width = n_msa * 8
    # Keep each BF16 tile near 16 MiB, allowing at least 16 query rows.
    capacity = max(16, min(128, 2**23 // (8 * max(n_tokens, value_width))))
    capacity = capacity // 16 * 16
    v = m.new_empty((8, n_tokens, value_width))
    w = m.new_empty((8, capacity, n_tokens))
    wv = m.new_empty((8, capacity, value_width))
    output = torch.empty_like(m)
    norm_m = module.layernorm_m
    norm_z = module.layernorm_z
    with torch.cuda.device(m.device):
        _project_values[(triton.cdiv(n_msa * n_tokens, 16),)](
            m,
            norm_m.weight,
            norm_m.bias,
            module.linear_no_bias_mv.weight,
            v,
            n_msa * n_tokens,
            n_tokens,
            value_width,
            norm_m.eps,
            enable_fp_fusion=False,
            num_stages=1,
        )
        for start in range(0, n_tokens, capacity):
            count = min(capacity, n_tokens - start)
            _project_pair_bias[(triton.cdiv(count * n_tokens, 16),)](
                z,
                norm_z.weight,
                norm_z.bias,
                module.linear_no_bias_z.weight,
                w,
                n_tokens,
                start,
                count,
                capacity,
                norm_z.eps,
                enable_fp_fusion=False,
                num_stages=1,
            )
            _softmax_keys[(count, 8)](
                w, n_tokens, capacity, triton.next_power_of_2(n_tokens)
            )
            _weighted_values[(triton.cdiv(count, 32), triton.cdiv(value_width, 64), 8)](
                w,
                v,
                wv,
                n_tokens,
                value_width,
                count,
                capacity,
            )
            _gate_and_project[(triton.cdiv(n_msa * count, 16),)](
                m,
                norm_m.weight,
                norm_m.bias,
                module.linear_no_bias_mg.weight,
                module.linear_no_bias_out.weight,
                wv,
                output,
                n_tokens,
                start,
                count,
                n_msa * count,
                capacity,
                value_width,
                norm_m.eps,
                enable_fp_fusion=False,
                num_stages=1,
            )
    return output

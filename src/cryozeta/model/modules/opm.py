# Copyright 2026 KiharaLab, Purdue University.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

_TRITON_OPM_PRECISION: ContextVar[str | None] = ContextVar(
    "triton_opm_precision", default="ieee"
)


def triton_opm_precision() -> str | None:
    """Return the active Triton OPM FP32 dot precision, or None if disabled."""
    return _TRITON_OPM_PRECISION.get()


@contextmanager
def use_triton_opm(
    enabled: bool = True, *, fp32_precision: str = "ieee"
) -> Iterator[None]:
    """Select Triton OPM and its FP32 dot precision for this inference call."""
    if fp32_precision not in ("ieee", "tf32x3"):
        raise ValueError(f"Unsupported Triton OPM FP32 precision: {fp32_precision!r}")
    token = _TRITON_OPM_PRECISION.set(fp32_precision if enabled else None)
    try:
        yield
    finally:
        _TRITON_OPM_PRECISION.reset(token)


def opm_chunked(a, b, weight, bias, norm, chunk_size=16, *, residual=None):
    """Contract MSA projections in chunks and normalize the pair update."""
    precision = _TRITON_OPM_PRECISION.get()
    if not torch.compiler.is_compiling() and precision is not None:
        from cryozeta.kernels.opm_triton import try_triton_opm

        output = try_triton_opm(
            a,
            b,
            weight,
            bias,
            norm,
            chunk_size,
            use_tf32x3=precision == "tf32x3",
            residual=residual,
        )
        if output is not None:
            return output
    return opm_chunked_reference(
        a, b, weight, bias, norm, chunk_size, residual=residual
    )


def opm_chunked_reference(a, b, weight, bias, norm, chunk_size=16, *, residual=None):
    """PyTorch contraction, output projection, and normalization."""
    left, right = a.shape[-3], b.shape[-3]
    batch_shape = torch.broadcast_shapes(a.shape[:-3], b.shape[:-3])
    shape = (*batch_shape, left, right, weight.shape[0])
    if residual is not None and residual.shape != shape:
        return residual.add_(
            opm_chunked_reference(a, b, weight, bias, norm, chunk_size)
        )
    out = a.new_empty(shape) if residual is None else residual
    if residual is not None:
        norm = norm.expand(shape[:-1])

    for start in range(0, left, chunk_size):
        end = min(start + chunk_size, left)
        outer = torch.einsum("...csh,...nsk->...cnhk", a[..., start:end, :, :], b)
        projected = F.linear(outer.flatten(-2), weight, bias)
        del outer
        tile = out[..., start:end, :, :]
        if residual is None:
            tile.copy_(projected)
        else:
            # The full output buffer used to round to a.dtype before division.
            projected = projected.to(a.dtype)
            projected.div_(norm[..., start:end, :].unsqueeze(-1))
            tile.add_(projected)

    if residual is None:
        out.div_(norm.unsqueeze(-1))
    return out

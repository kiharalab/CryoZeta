# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import partial, partialmethod

import torch
import torch.nn as nn

from cryozeta.openfold_local.model.primitives import Attention, LayerNorm, Linear
from cryozeta.openfold_local.utils.chunk_utils import chunk_layer
from cryozeta.openfold_local.utils.tensor_utils import add, permute_final_dims


class TriangleAttention(nn.Module):
    def __init__(self, c_in, c_hidden, no_heads, starting=True, inf=1e9):
        """
        Args:
            c_in:
                Input channel dimension
            c_hidden:
                Overall hidden channel dimension (not per-head)
            no_heads:
                Number of attention heads
        """
        super().__init__()

        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.starting = starting
        self.inf = inf
        self.use_triton_pair_bias = False

        self.layer_norm = LayerNorm(self.c_in)

        self.linear = Linear(c_in, self.no_heads, bias=False, init="normal")

        self.mha = Attention(
            self.c_in, self.c_in, self.c_in, self.c_hidden, self.no_heads
        )
        self.mha.inf = inf

    def _uses_triton(self, x: torch.Tensor, use_lma: bool) -> bool:
        return (
            x.is_cuda
            and not (self.training or use_lma or torch.is_grad_enabled())
            and not torch.compiler.is_compiling()
            and getattr(self.mha, "inference_triangle_backend", "default") == "triton"
        )

    @torch.jit.ignore
    def _chunk(
        self,
        x: torch.Tensor,
        biases: list[torch.Tensor],
        chunk_size: int,
        use_lma: bool = False,
        inplace_safe: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            x.ndim == 4
            and x.size(0) > 1
            and all(bias.ndim == 5 for bias in biases)
            and self._uses_triton(x, use_lma)
        ):
            # Flattening batch and row together would replicate the shared pair
            # bias once per row. Keep each sample's bias as a broadcast view.
            out = x if inplace_safe else torch.empty_like(x)
            for batch, sample in enumerate(x.unbind()):
                sample_biases = [
                    bias[0 if bias.size(0) == 1 else batch] for bias in biases
                ]
                self._chunk(sample, sample_biases, chunk_size, out=out[batch])
            return out

        mha_inputs = {
            "q_x": x,
            "kv_x": x,
            "biases": biases,
        }

        return chunk_layer(
            partial(
                self.mha,
                triangle_mask_is_raw=True,
                use_lma=use_lma,
            ),
            mha_inputs,
            chunk_size=chunk_size,
            no_batch_dims=len(x.shape[:-2]),
            _out=x if inplace_safe else out,
        )

    def add_residual(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        chunk_size: int | None = None,
        use_lma: bool = False,
        inplace_safe: bool = False,
        dropout: nn.Module | None = None,
    ) -> torch.Tensor:
        if (
            inplace_safe
            and self._uses_triton(x, use_lma)
            and (dropout is None or not dropout.training)
            and not self.use_triton_pair_bias
        ):
            from cryozeta.kernels.point_residue_attn_triton import (
                try_triangle_attention_fused,
            )

            fused = try_triangle_attention_fused(
                self, x, mask=mask, residual=x, inplace_safe=True
            )
            if fused is not None:
                return fused
        if (
            inplace_safe
            and self.use_triton_pair_bias
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and (dropout is None or not dropout.training)
            and chunk_size is not None
            and chunk_size > 0
            and x.is_cuda
            and (x.ndim == 3 or (x.ndim == 4 and x.size(0) == 1))
            and (mask is None or mask.shape == x.shape[:-1])
            and self._try_add_streamed_residual_(x, mask, chunk_size, use_lma)
        ):
            return x
        update = self(
            x,
            mask=mask,
            chunk_size=chunk_size,
            use_lma=use_lma,
            inplace_safe=inplace_safe,
        )
        if dropout is not None:
            update = dropout(update)
        return add(x, update, inplace=inplace_safe)

    def _try_add_streamed_residual_(self, x, mask, chunk_size, use_lma) -> bool:
        from cryozeta.kernels.pair_bias_triton import try_project_pair_bias

        if x.ndim == 4:
            x = x.squeeze(0)
            mask = None if mask is None else mask.squeeze(0)
        if not self.starting:
            x = x.transpose(-2, -3)
            mask = None if mask is None else mask.transpose(-1, -2)
        if not (x.is_contiguous() or x.transpose(-2, -3).is_contiguous()):
            return False
        if x.size(0) != x.size(1):
            return False
        bias = try_project_pair_bias(x, self.layer_norm, self.linear)
        if bias is None:
            return False
        bias = bias.unsqueeze(0)
        if mask is None:
            mask = x.new_ones((1, x.size(-2))).expand(x.shape[:-1])

        # Bias is fixed from the original x. Each attention row then reads only
        # its own normalized inputs, so it is safe to overwrite completed rows.
        for start in range(0, x.size(0), chunk_size):
            rows = slice(start, start + chunk_size)
            normalized = self.layer_norm(x[rows])
            update = self.mha(
                q_x=normalized,
                kv_x=normalized,
                biases=[mask[rows, None, None, :], bias],
                triangle_mask_is_raw=True,
                use_lma=use_lma,
            )
            x[rows].add_(update.to(normalized.dtype))
            del normalized, update
        return True

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        use_memory_efficient_kernel: bool = False,
        use_deepspeed_evo_attention: bool = False,
        use_lma: bool = False,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:
                [*, I, J, C_in] input tensor (e.g. the pair representation)
        Returns:
            [*, I, J, C_in] output tensor
        """
        if mask is None:
            # [*, I, J]
            mask = x.new_ones(
                x.shape[:-1],
            )

        # LayerNorm and the bias projection act independently on each pair.
        # Run them before the ending-node transpose to avoid packing all of x.
        transpose_after_projection = (
            not self.starting
            and chunk_size is not None
            and x.ndim in (3, 4)
            and mask.ndim == x.ndim - 1
            and x.is_contiguous()
            and self._uses_triton(x, use_lma)
        )
        if not self.starting and not transpose_after_projection:
            x = x.transpose(-2, -3)

        # [*, I, J, C_in]
        x = self.layer_norm(x)
        triangle_bias = self.linear(x)
        if transpose_after_projection:
            x = x.transpose(-2, -3)
            triangle_bias = triangle_bias.transpose(-2, -3)
        if not self.starting:
            mask = mask.transpose(-1, -2)

        # [*, I, 1, 1, J] The attention backend converts the raw mask as needed.
        mask_bias = mask[..., :, None, None, :]

        # [*, H, I, J]
        triangle_bias = permute_final_dims(triangle_bias, (2, 0, 1))

        # [*, 1, H, I, J]
        triangle_bias = triangle_bias.unsqueeze(-4)

        biases = [mask_bias, triangle_bias]

        if chunk_size is not None:
            x = self._chunk(
                x,
                biases,
                chunk_size,
                use_lma=use_lma,
                inplace_safe=inplace_safe,
            )
        else:
            x = self.mha(
                q_x=x,
                kv_x=x,
                biases=biases,
                triangle_mask_is_raw=True,
                use_lma=use_lma,
            )

        if not self.starting:
            x = x.transpose(-2, -3)

        return x


# Implements Algorithm 13
TriangleAttentionStartingNode = TriangleAttention


class TriangleAttentionEndingNode(TriangleAttention):
    """
    Implements Algorithm 14.
    """

    __init__ = partialmethod(TriangleAttention.__init__, starting=False)

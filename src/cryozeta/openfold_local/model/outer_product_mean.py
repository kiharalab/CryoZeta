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


import torch
import torch.nn as nn

from cryozeta.model.modules.opm import opm_chunked, triton_opm_precision
from cryozeta.openfold_local.model.primitives import Linear
from cryozeta.openfold_local.utils.precision_utils import is_fp16_enabled


class OuterProductMean(nn.Module):
    """
    Implements Algorithm 10.
    """

    def __init__(self, c_m, c_z, c_hidden, eps=1e-3):
        """
        Args:
            c_m:
                MSA embedding channel dimension
            c_z:
                Pair embedding channel dimension
            c_hidden:
                Hidden channel dimension
        """
        super().__init__()

        self.c_m = c_m
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.eps = eps
        self.use_triton_projection = True
        self.use_tiled_projection = False

        self.layer_norm = nn.LayerNorm(c_m)
        self.linear_1 = Linear(c_m, c_hidden)
        self.linear_2 = Linear(c_m, c_hidden)
        self.linear_out = Linear(c_hidden**2, c_z, init="final")

    def _forward_reference(
        self,
        m: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Straightforward PyTorch reference for training and unsupported inputs."""
        if mask is None:
            mask = m.new_ones(m.shape[:-1])

        # [*, N_seq, N_res, C_m]
        ln = self.layer_norm(m)

        # [*, N_seq, N_res, C]
        mask = mask.unsqueeze(-1)
        a = self.linear_1(ln) * mask
        b = self.linear_2(ln) * mask
        del ln

        # Transpose to [*, N_res, N_seq, C]
        a = a.transpose(-2, -3).contiguous()
        b = b.transpose(-2, -3).contiguous()

        # Norm: [*, N_res, N_res]
        norm = torch.einsum("...abc,...adc->...bdc", mask, mask)
        norm = (norm + self.eps).squeeze(-1)

        return opm_chunked(
            a, b, self.linear_out.weight, self.linear_out.bias, norm, residual=residual
        )

    def _forward(
        self,
        m: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            m:
                [*, N_seq, N_res, C_m] MSA embedding
            mask:
                [*, N_seq, N_res] MSA mask
            residual:
                Optional private pair buffer to update in place during inference.
        Returns:
            [*, N_res, N_res, C_z] pair embedding update
        """
        precision = triton_opm_precision()
        if (
            precision is not None
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and m.is_cuda
        ):
            from cryozeta.kernels.opm_triton import try_outer_product_mean

            output = try_outer_product_mean(
                m,
                self.layer_norm,
                self.linear_1,
                self.linear_2,
                self.linear_out,
                self.eps,
                mask=mask,
                residual=residual,
                use_tf32x3=precision == "tf32x3",
            )
            if output is not None:
                return output

        return self._forward_reference(m, mask=mask, residual=residual)

    def forward(
        self,
        m: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if is_fp16_enabled():
            with torch.amp.autocast("cuda", enabled=False):
                return self._forward(m.float(), mask, residual=residual)
        return self._forward(m, mask, residual=residual)

# Copyright (C) 2026 KiharaLab, Purdue University
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import functools
import math
import operator
import os
import time
import weakref
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch.profiler import record_function
from tqdm import tqdm

from cryozeta.em.fitting import (
    FitModelPoints,
    FitModelPointsTeaser,
    FitModelVESPER,
    PointResidueMatching,
    SetPntResAffinity,
)
from cryozeta.em.strucblur import MapScorer
from cryozeta.model import sample_confidence
from cryozeta.model.diffusion_sampler import (
    InferenceNoiseScheduler,
    sample_diffusion,
)
from cryozeta.model.utils import (
    autocasting_disable_decorator,
    simple_merge_dict_list,
)
from cryozeta.openfold_local.model.primitives import LayerNorm
from cryozeta.utils.progress import (
    ProgressTracker,
    emit_progress,
    progress_context,
    progress_enabled,
)

from .modules.confidence import ConfidenceHead
from .modules.diffusion import DiffusionModule
from .modules.embedders import InputFeatureEmbedder, RelativePositionEncoding
from .modules.empairformer import (
    EMPairformerStack,
    MSAModule,
    MSAPairWeightedAveraging,
    TemplateEmbedder,
)
from .modules.head import DistogramHead, PointNoiseHead, PointResidueClassHead
from .modules.primitives import LinearNoBias, Transition


def _count_protein_chain_breaks(ca_coordinate, sequences):
    counts = torch.zeros(
        ca_coordinate.shape[0], dtype=torch.long, device=ca_coordinate.device
    )
    offset = 0
    for entry in sequences:
        kind, chain = next(iter(entry.items()))
        if kind in ("ligand", "ion"):
            continue
        length = len(chain["sequence"])
        for _ in range(chain["count"]):
            if kind == "proteinChain":
                coords = ca_coordinate[:, offset : offset + length]
                distances = torch.norm(coords[:, 1:] - coords[:, :-1], dim=-1)
                counts += (distances > 4).sum(dim=-1)
            offset += length
    return counts.tolist()


def _cuda_host_unregister(ptr: int) -> None:
    try:
        torch.cuda.cudart().cudaHostUnregister(ptr)
    except Exception:
        pass


class CryoZeta(nn.Module):
    """
    Implements Algorithm 1 [Main Inference Loop] in AF3
    """

    def __init__(self, configs) -> None:
        super().__init__()
        self.configs = configs

        # Some constants
        self.N_cycle = self.configs.model.N_cycle
        self.N_model_seed = self.configs.model.N_model_seed

        # Diffusion scheduler
        self.inference_noise_scheduler = InferenceNoiseScheduler(
            **configs.inference_noise_scheduler
        )

        # Model
        self.input_embedder = InputFeatureEmbedder(**configs.model.input_embedder)
        self.relative_position_encoding = RelativePositionEncoding(
            **configs.model.relative_position_encoding
        )
        self.template_embedder = TemplateEmbedder(**configs.model.template_embedder)
        self.msa_module = MSAModule(
            **configs.model.msa_module,
            msa_configs=configs.data.get("msa", {}),
        )
        self.empairformer_stack = EMPairformerStack(**configs.model.empairformer)
        self.diffusion_module = DiffusionModule(**configs.model.diffusion_module)
        self.distogram_head = DistogramHead(**configs.model.distogram_head)
        self.point_residue_head = PointResidueClassHead(
            **configs.model.point_residue_class
        )
        self.point_noise_head = PointNoiseHead(**configs.model.point_noise)
        self.use_confidence_head = getattr(
            configs.infer_setting, "use_confidence_head", False
        )
        self.confidence_head = ConfidenceHead(
            **configs.model.confidence_head,
            use_triton_transition=getattr(
                configs.infer_setting, "use_triton_confidence_transition", False
            ),
        )
        chunk_budget_mib = getattr(
            configs.infer_setting, "transition_chunk_budget_mib", 0
        )
        if chunk_budget_mib < 0:
            raise ValueError("transition_chunk_budget_mib must be non-negative")
        if chunk_budget_mib:
            for module in self.modules():
                if isinstance(module, Transition):
                    module.inference_chunk_budget_bytes = chunk_budget_mib * 1024**2

        if getattr(configs.infer_setting, "use_triton_msa_weighted_averaging", False):
            for module in self.msa_module.modules():
                if isinstance(module, MSAPairWeightedAveraging):
                    module.use_triton = True

        self.c_s, self.c_z, self.c_s_inputs, self.c_pz, self.c_p = (
            configs.c_s,
            configs.c_z,
            configs.c_s_inputs,
            configs.c_pz,
            configs.c_p,
        )
        self.linear_no_bias_sinit = LinearNoBias(
            in_features=self.c_s_inputs, out_features=self.c_s
        )
        self.linear_no_bias_zinit1 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_zinit2 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_pzinit = LinearNoBias(
            in_features=self.c_pz, out_features=self.c_pz
        )
        self.linear_no_bias_pinit = LinearNoBias(
            in_features=self.c_p, out_features=self.c_p
        )
        self.linear_no_bias_token_bond = LinearNoBias(
            in_features=1, out_features=self.c_z
        )
        self.linear_no_bias_z_cycle = LinearNoBias(
            in_features=self.c_z, out_features=self.c_z
        )
        self.linear_no_bias_s = LinearNoBias(
            in_features=self.c_s, out_features=self.c_s
        )
        self.linear_no_bias_pz = LinearNoBias(
            in_features=self.c_pz, out_features=self.c_pz
        )
        self.linear_no_bias_p = LinearNoBias(
            in_features=self.c_p, out_features=self.c_p
        )
        self.layernorm_z_cycle = LayerNorm(self.c_z)
        self.layernorm_s = LayerNorm(self.c_s)
        self.layernorm_pz = LayerNorm(self.c_pz)
        self.layernorm_p = LayerNorm(self.c_p)

        # Zero init the recycling layer
        nn.init.zeros_(self.linear_no_bias_z_cycle.weight)
        nn.init.zeros_(self.linear_no_bias_s.weight)
        nn.init.zeros_(self.linear_no_bias_pz.weight)
        nn.init.zeros_(self.linear_no_bias_p.weight)

    # Modules only used during trunk (empairformer) phase — safe to offload after.
    _TRUNK_MODULE_NAMES = (
        "input_embedder",
        "relative_position_encoding",
        "template_embedder",
        "msa_module",
        "empairformer_stack",
        "linear_no_bias_sinit",
        "linear_no_bias_zinit1",
        "linear_no_bias_zinit2",
        "linear_no_bias_pzinit",
        "linear_no_bias_pinit",
        "linear_no_bias_token_bond",
        "linear_no_bias_z_cycle",
        "linear_no_bias_s",
        "linear_no_bias_pz",
        "linear_no_bias_p",
        "layernorm_z_cycle",
        "layernorm_s",
        "layernorm_pz",
        "layernorm_p",
    )

    def _offload_trunk(self) -> None:
        """Move trunk modules to CPU to free GPU VRAM after empairformer output."""
        for name in self._TRUNK_MODULE_NAMES:
            getattr(self, name).to("cpu")
        torch.cuda.empty_cache()

    def _reload_trunk(self, device: torch.device) -> None:
        """Move trunk modules back to GPU."""
        for name in self._TRUNK_MODULE_NAMES:
            getattr(self, name).to(device)

    @staticmethod
    def _pin_recycling_init(tensor: torch.Tensor) -> torch.Tensor:
        # Pageable allocation has exact-size RSS; pin_memory=True would round the
        # block up to a power of two in the caching host allocator and keep it.
        host = torch.empty_like(tensor, device="cpu")
        storage = host.untyped_storage()
        ptr = host.data_ptr()
        nbytes = storage.nbytes()
        if nbytes > 0:
            try:
                err = int(torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0))
            except Exception:
                err = -1
            if err == 0:
                # Bind to the underlying storage so views keep the registration alive,
                # and skip atexit teardown when the CUDA runtime may already be unloading.
                finalizer = weakref.finalize(storage, _cuda_host_unregister, ptr)
                finalizer.atexit = False
        # Complete the device-to-host copy before handing the snapshot to recycling.
        return host.copy_(tensor)

    def get_empairformer_output(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        inplace_safe: bool = False,
        chunk_size: int | None = None,
        *,
        release_em_inputs: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        The forward pass from the input to empairformer output

        Args:
            input_feature_dict (dict[str, Any]): input features
            N_cycle (int): number of cycles
            inplace_safe (bool): Whether it is safe to use inplace operations. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.
            release_em_inputs (bool): Remove the raw EM pair features after embedding.

        Returns:
            Tuple[torch.Tensor, ...]: s_inputs, s, z
        """
        emit_trunk = (
            progress_enabled()
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        trunk_tracker: ProgressTracker | None = None
        n_blocks = 1
        if emit_trunk:
            stack_n_blocks = getattr(self.empairformer_stack, "n_blocks", None)
            if stack_n_blocks is None:
                stack_blocks = getattr(self.empairformer_stack, "blocks", None)
                stack_n_blocks = len(stack_blocks) if stack_blocks is not None else 1
            n_blocks = max(1, int(stack_n_blocks))
            trunk_tracker = ProgressTracker(
                "trunk",
                total=N_cycle * n_blocks,
                unit="blocks",
                label="Embedding trunk inputs",
                enabled=True,
            )
            trunk_tracker.start(completed=0)

        # Line 1-5
        with record_function("input_embedding"):
            s_inputs, pz_inputs, p_inputs = self.input_embedder(
                input_feature_dict, inplace_safe=False, chunk_size=chunk_size
            )  # [..., N_token, 449]
            if release_em_inputs:
                del input_feature_dict["p"], input_feature_dict["pz"]
            s_init = self.linear_no_bias_sinit(s_inputs)  #  [..., N_token, c_s]
            z_init = (
                self.linear_no_bias_zinit1(s_init)[..., None, :]
                + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
            )  #  [..., N_token, N_token, c_z]
            pz_init = self.linear_no_bias_pzinit(pz_inputs)
            del pz_inputs
            p_init = self.linear_no_bias_pinit(p_inputs)
            del p_inputs

            if inplace_safe:
                z_init += self.relative_position_encoding(input_feature_dict)
                z_init += self.linear_no_bias_token_bond(
                    input_feature_dict["token_bonds"].unsqueeze(dim=-1)
                )
            else:
                z_init = z_init + self.relative_position_encoding(input_feature_dict)
                z_init = z_init + self.linear_no_bias_token_bond(
                    input_feature_dict["token_bonds"].unsqueeze(dim=-1)
                )
        # Line 6
        recycle_z = None
        if (
            getattr(self.configs.infer_setting, "use_triton_pair_recycling", False)
            and inplace_safe
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and N_cycle > 0
            and z_init.is_cuda
            and z_init.dtype == torch.bfloat16
            and z_init.is_contiguous()
            and z_init.ndim == 3
            and z_init.shape[-1] == 128
            and z_init.numel() >= 2**20
            and (
                torch.is_autocast_enabled("cuda")
                or self.linear_no_bias_z_cycle.weight.dtype == torch.bfloat16
            )
        ):
            from cryozeta.kernels.pair_projection_triton import supports_bf16_fusion
            from cryozeta.kernels.pair_recycling_triton import recycle_pair

            if supports_bf16_fusion(
                z_init, self.layernorm_z_cycle, self.linear_no_bias_z_cycle
            ):
                recycle_z = recycle_pair

        z = torch.zeros_like(z_init) if recycle_z is None else None
        s = torch.zeros_like(s_init)
        pz = torch.zeros_like(pz_init)
        p = torch.zeros_like(p_init)

        # Line 7-13 recycling
        offload_init = (
            inplace_safe
            and not self.training
            and z_init.is_cuda
            and N_cycle > 1
            and not torch.compiler.is_compiling()
        )
        device = z_init.device
        if trunk_tracker is not None:
            trunk_tracker.reset_timer()
            if N_cycle == 0:
                trunk_tracker.finish(label="Trunk complete")
        for _cycle_no in tqdm(
            range(N_cycle),
            total=N_cycle,
            desc="EMPairformer cycles",
            leave=False,
            dynamic_ncols=True,
            disable=emit_trunk,
        ):
            cycle_num = _cycle_no + 1
            if trunk_tracker is not None and _cycle_no == 0:
                trunk_tracker.update(0, label=f"Trunk cycle 1/{N_cycle}")
            final_inplace_cycle = inplace_safe and _cycle_no + 1 == N_cycle
            with torch.no_grad(), record_function(f"recycling_cycle_{_cycle_no}"):
                if recycle_z is not None and (
                    z is None
                    or (
                        z.shape == z_init.shape
                        and z.device == device
                        and z.dtype == z_init.dtype
                        and z.is_contiguous()
                    )
                ):
                    z = recycle_z(
                        z_init.to(device, non_blocking=True)
                        if offload_init
                        else z_init,
                        z,
                        self.layernorm_z_cycle,
                        self.linear_no_bias_z_cycle,
                    )
                else:
                    # The previous activation is dead after projection. Reload the
                    # snapshot only when it is needed for the residual addition.
                    z = self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
                    z = (
                        z_init.to(device, non_blocking=True) if offload_init else z_init
                    ) + z
                if final_inplace_cycle:
                    del z_init
                elif offload_init and _cycle_no == 0:
                    z_init = self._pin_recycling_init(z_init)
                if inplace_safe:
                    with record_function("template_embedding"):
                        if self.template_embedder.n_blocks > 0:
                            z += self.template_embedder(
                                input_feature_dict,
                                z,
                                use_lma=self.configs.use_lma,
                                inplace_safe=inplace_safe,
                                chunk_size=chunk_size,
                            )
                    with record_function("msa_module"):
                        z = self.msa_module(
                            input_feature_dict,
                            z,
                            s_inputs,
                            pair_mask=None,
                            use_lma=self.configs.use_lma,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                else:
                    with record_function("template_embedding"):
                        if self.template_embedder.n_blocks > 0:
                            z = z + self.template_embedder(
                                input_feature_dict,
                                z,
                                use_lma=self.configs.use_lma,
                                inplace_safe=inplace_safe,
                                chunk_size=chunk_size,
                            )
                    with record_function("msa_module"):
                        z = self.msa_module(
                            input_feature_dict,
                            z,
                            s_inputs,
                            pair_mask=None,
                            use_lma=self.configs.use_lma,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                pz = self.linear_no_bias_pz(self.layernorm_pz(pz))
                pz = (
                    pz_init.to(device, non_blocking=True) if offload_init else pz_init
                ) + pz
                if final_inplace_cycle:
                    del pz_init
                elif offload_init and _cycle_no == 0:
                    pz_init = self._pin_recycling_init(pz_init)

                p = self.linear_no_bias_p(self.layernorm_p(p))
                p = (
                    p_init.to(device, non_blocking=True) if offload_init else p_init
                ) + p

                if final_inplace_cycle:
                    del p_init
                elif offload_init and _cycle_no == 0:
                    p_init = self._pin_recycling_init(p_init)

                with record_function("empairformer_stack"):
                    cycle_block_emitted = False
                    stack_kwargs: dict[str, Any] = {}
                    if trunk_tracker is not None:

                        def _on_block_done(
                            block_idx: int,
                            stack_blocks: int,
                            *,
                            _cycle_idx: int = _cycle_no,
                            _cycle_num: int = cycle_num,
                        ) -> None:
                            nonlocal cycle_block_emitted
                            cycle_block_emitted = True
                            trunk_tracker.update(
                                _cycle_idx * stack_blocks + block_idx,
                                label=(
                                    f"Trunk cycle {_cycle_num}/{N_cycle}, "
                                    f"block {block_idx}/{stack_blocks}"
                                ),
                                total=N_cycle * stack_blocks,
                            )

                        stack_kwargs["on_block_done"] = _on_block_done

                    s, z, pz, p = self.empairformer_stack(
                        s,
                        z,
                        pz,
                        p,
                        pair_mask=input_feature_dict["pair_mask"],
                        use_lma=self.configs.use_lma,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                        **stack_kwargs,
                    )
                    if trunk_tracker is not None and not cycle_block_emitted:
                        trunk_tracker.update(
                            cycle_num * n_blocks,
                            label=f"Trunk cycle {cycle_num}/{N_cycle}",
                        )

                if self.configs.use_affinity:
                    with record_function("affinity_update"):
                        with torch.no_grad():
                            distogram = self.point_residue_head(pz.unsqueeze(0))
                        res2pnts, _ = PointResidueMatching(distogram.squeeze(0))
                        if res2pnts:
                            affinity = SetPntResAffinity(
                                res2pnts,
                                input_feature_dict["asym_id"],
                                input_feature_dict["entity_id"],
                                input_feature_dict["sym_id"],
                                input_feature_dict["em_support_points"],
                            )

                            pz = pz.clone()
                            pz[..., -1] = affinity

        return s_inputs, s, z, pz, p

    def sample_diffusion(self, **kwargs) -> torch.Tensor:
        """
        Samples diffusion process based on the provided configurations.

        Returns:
            torch.Tensor: The result of the diffusion sampling process.
        """
        _configs = {
            key: self.configs.sample_diffusion.get(key)
            for key in [
                "gamma0",
                "gamma_min",
                "noise_scale_lambda",
                "step_scale_eta",
            ]
        }
        _configs.update(
            {
                "attn_chunk_size": self.configs.infer_setting.chunk_size,
                "diffusion_chunk_size": self.configs.infer_setting.sample_diffusion_chunk_size,
                "pair_bias_cache_mib": self.configs.infer_setting.get(
                    "diffusion_pair_bias_cache_mib", 0
                ),
                "cache_atom_conditioning": self.configs.infer_setting.get(
                    "cache_diffusion_atom_conditioning", False
                ),
            }
        )
        return autocasting_disable_decorator(True)(sample_diffusion)(
            **_configs, **kwargs
        )

    def run_confidence_head(self, *args, **kwargs):
        """
        Runs the confidence head with optional automatic mixed precision (AMP) disabled.

        Returns:
            Any: The output of the confidence head.
        """
        return autocasting_disable_decorator(self.configs.skip_amp.confidence_head)(
            self.confidence_head
        )(*args, **kwargs)

    def main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        inplace_safe: bool = True,
        chunk_size: int | None = 4,
        N_model_seed: int = 1,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Main inference loop (multiple model seeds) for the Alphafold3 model.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            N_cycle (int): Number of cycles.
            inplace_safe (bool): Whether to use inplace operations safely. Defaults to True.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to 4.
            N_model_seed (int): Number of model seeds. Defaults to 1.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        pred_dicts = []
        log_dicts = []
        time_trackers = []
        for seed_idx in range(N_model_seed):
            seed_prefix = (
                f"Model seed {seed_idx + 1}/{N_model_seed}" if N_model_seed > 1 else ""
            )
            with progress_context(seed_prefix):
                pred_dict, log_dict, time_tracker = self._main_inference_loop(
                    input_feature_dict=dict(input_feature_dict)
                    if N_model_seed > 1
                    else input_feature_dict,
                    N_cycle=N_cycle,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            pred_dicts.append(pred_dict)
            log_dicts.append(log_dict)
            time_trackers.append(time_tracker)

        # Combine outputs of multiple models
        def _cat(dict_list, key):
            return torch.cat([x[key] for x in dict_list], dim=0)

        def _list_join(dict_list, key):
            return functools.reduce(operator.iadd, [x[key] for x in dict_list], [])

        all_pred_dict = {
            "coordinate": _cat(pred_dicts, "coordinate"),
            "point_residue_logits": _cat(pred_dicts, "point_residue_logits"),
            "point_noise_logits": _cat(pred_dicts, "point_noise_logits"),
        }

        if "summary_confidence" in pred_dicts[0]:
            for key in ("summary_confidence", "full_data"):
                all_pred_dict[key] = _list_join(pred_dicts, key)
            for key in ("plddt", "pae", "pde", "resolved"):
                all_pred_dict[key] = _cat(pred_dicts, key)

        if all(pred_dict["coordinate_svd_0.8"] is not None for pred_dict in pred_dicts):
            all_pred_dict["coordinate_svd_0.8"] = _cat(pred_dicts, "coordinate_svd_0.8")
        if all(pred_dict["coordinate_svd_0.4"] is not None for pred_dict in pred_dicts):
            all_pred_dict["coordinate_svd_0.4"] = _cat(pred_dicts, "coordinate_svd_0.4")
        if all(pred_dict["coordinate_teaser"] is not None for pred_dict in pred_dicts):
            all_pred_dict["coordinate_teaser"] = _cat(pred_dicts, "coordinate_teaser")
        if all(pred_dict["coordinate_vesper"] is not None for pred_dict in pred_dicts):
            all_pred_dict["coordinate_vesper"] = _cat(pred_dicts, "coordinate_vesper")
            all_pred_dict["vesper_sample_valid"] = _list_join(
                pred_dicts, "vesper_sample_valid"
            )
        if all(
            pred_dict["coordinate_superimposed"] is not None for pred_dict in pred_dicts
        ):
            fits = []
            sample_offset = 0
            for pred_dict in pred_dicts:
                fits.extend(
                    {**fit, "sample_idx": fit["sample_idx"] + sample_offset}
                    for fit in pred_dict["superimposed_fits"]
                )
                sample_offset += pred_dict["coordinate"].shape[0]
            if any(fit["method"] is not None for fit in fits):
                all_pred_dict["coordinate_superimposed"] = _cat(
                    pred_dicts, "coordinate_superimposed"
                )
                all_pred_dict["superimposed_fits"] = fits
            else:
                logger.warning(
                    "{}: VESPER produced no registered pose. Keeping raw predictions.",
                    input_feature_dict["pdb_id"],
                )

        all_log_dict = simple_merge_dict_list(log_dicts)
        all_time_dict = simple_merge_dict_list(time_trackers)
        return all_pred_dict, all_log_dict, all_time_dict

    def _main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        inplace_safe: bool = True,
        chunk_size: int | None = 4,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Main inference loop (single model seed) for the Alphafold3 model.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        step_st = time.time()

        # If a previous sample raised an exception after _offload_trunk() was called (e.g.
        # OOM in the confidence head), the trunk modules may still be on CPU.  Reload them
        # here before touching any of them to avoid a device-mismatch crash.
        try:
            _trunk_device = next(self.input_embedder.parameters()).device
        except StopIteration:
            _trunk_device = None
        target_device = input_feature_dict["residue_index"].device
        if _trunk_device is not None and _trunk_device != target_device:
            logger.warning("Reloading trunk modules to {}.", target_device)
            self._reload_trunk(target_device)
            self.point_residue_head.to(target_device)
            self.point_noise_head.to(target_device)
            if self.use_confidence_head:
                self.distogram_head.to(target_device)

        if inplace_safe:
            self.diffusion_module.to("cpu")

        N_token = input_feature_dict["residue_index"].shape[-1]

        log_dict = {}
        pred_dict = {}
        time_tracker = {}

        with record_function("empairformer_output"):
            s_inputs, s, z, pz, _p = self.get_empairformer_output(
                input_feature_dict=input_feature_dict,
                N_cycle=N_cycle,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                release_em_inputs=inplace_safe,
            )
        # The final point-pair state is trunk-only.
        del _p
        for key in tuple(input_feature_dict):
            if "template_" in key or key in {
                "msa",
                "has_deletion",
                "deletion_value",
                "profile",
                "deletion_mean",
                "token_bonds",
                "p",
                "pz",
            }:
                del input_feature_dict[key]
        torch.cuda.empty_cache()

        # Offload trunk modules to CPU — they are never used again in this loop.
        # Frees ~800MB-1.5GB of VRAM for diffusion and confidence phases.
        trunk_device = s_inputs.device
        self._offload_trunk()

        step_trunk = time.time()
        time_tracker.update({"empairformer": step_trunk - step_st})
        logger.info(
            f"EMPairformer done in {step_trunk - step_st:.1f}s. Starting diffusion sampling..."
        )
        # Point heads only read the final trunk state. Retain their logits
        # through diffusion instead of the full point–residue representation.
        if inplace_safe:
            with record_function("point_prediction_heads"):
                point_residue_logits = self.point_residue_head(pz.unsqueeze(0))
                point_noise_logits = self.point_noise_head(pz.unsqueeze(0))
            del pz

        # Sample diffusion
        # [..., N_sample, N_atom, 3]
        N_sample = self.configs.sample_diffusion["N_sample"]
        N_step = self.configs.sample_diffusion["N_step"]
        emit_stages = (
            progress_enabled()
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if emit_stages:
            diffusion_chunk_size = (
                self.configs.infer_setting.sample_diffusion_chunk_size
            )
            if diffusion_chunk_size is None:
                no_chunks = 1
            else:
                no_chunks = N_sample // diffusion_chunk_size + (
                    N_sample % diffusion_chunk_size != 0
                )
            emit_progress(
                "diffusion",
                "Preparing diffusion conditioning",
                0,
                no_chunks * N_step,
                "steps",
                eta_seconds=None,
            )

        noise_schedule = self.inference_noise_scheduler(
            N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype
        )
        with record_function("diffusion_sampling"):
            self.diffusion_module.to(trunk_device)
            cached_pair_z = None
            if not torch.is_grad_enabled():
                with torch.autocast(device_type="cuda", enabled=False):
                    cached_pair_z = self.diffusion_module.compute_pair_conditioning(
                        z_trunk=z,
                        input_feature_dict=input_feature_dict,
                        inplace_safe=inplace_safe,
                        trunk_dtype=torch.float32,
                    )
                if not self.use_confidence_head:
                    del z
            pred_dict["coordinate"] = self.sample_diffusion(
                denoise_net=self.diffusion_module,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s,
                z_trunk=z if cached_pair_z is None else None,
                cached_pair_z=cached_pair_z,
                N_sample=N_sample,
                noise_schedule=noise_schedule,
                inplace_safe=inplace_safe,
            )

        if not self.use_confidence_head:
            del s_inputs, s
            if cached_pair_z is None:
                del z
        del cached_pair_z
        if inplace_safe:
            self.diffusion_module.to("cpu")

        step_diffusion = time.time()
        time_tracker.update({"diffusion": step_diffusion - step_trunk})
        logger.info(
            f"Diffusion sampling done in {step_diffusion - step_trunk:.1f}s. Starting model fitting..."
        )
        if N_token > 2000:
            torch.cuda.empty_cache()

        with record_function("prediction_heads"):
            if self.use_confidence_head:
                pred_dict["contact_probs"] = sample_confidence.compute_contact_prob(
                    distogram_logits=self.distogram_head(z),
                    **sample_confidence.get_bin_params(self.configs.loss.distogram),
                )
            if not inplace_safe:
                point_residue_logits = self.point_residue_head(pz.unsqueeze(0))
                point_noise_logits = self.point_noise_head(pz.unsqueeze(0))
                del pz
            pred_dict["point_residue_logits"] = point_residue_logits
            pred_dict["point_noise_logits"] = point_noise_logits
            del point_residue_logits, point_noise_logits

        ca_mask = input_feature_dict["atom_array"].centre_atom_mask
        ca_mask = ca_mask.astype(bool)
        ca_coordinate = pred_dict["coordinate"][..., ca_mask, :]

        pdb_id = input_feature_dict["pdb_id"]
        elements = input_feature_dict["atom_array"].element  # element symbols

        num_big_distances = _count_protein_chain_breaks(
            ca_coordinate, input_feature_dict["sequences"]
        )

        fit_tracker = ProgressTracker(
            "fitting",
            total=4 if self.use_confidence_head else 3,
            unit="methods",
            label="Model fitting (SVD 0.8)",
            enabled=emit_stages,
        )
        fit_tracker.start(completed=0)

        with record_function("model_fitting"):
            score_map = MapScorer(
                input_feature_dict.get("map_path"),
                input_feature_dict.get("resolution"),
                input_feature_dict.get("contour_level"),
            )
            coordinate_svd_08, recall_score_svd_08, ccc_mask_svd_08, ccc_box_svd_08 = (
                FitModelPoints(
                    pred_dict["point_residue_logits"],
                    ca_coordinate,
                    pred_dict["coordinate"],
                    elements,
                    input_feature_dict["em_support_points"],
                    input_feature_dict["all_support_points"],
                    0.8,
                    input_feature_dict["dump_dir"],
                    pdb_id,
                    score_map=score_map,
                )
            )
            if coordinate_svd_08 is None:
                logger.info("FitModelPoints (0.8 threshold) returned None")
            fit_tracker.update(1, label="Model fitting (SVD 0.4)")
            coordinate_svd_04, recall_score_svd_04, ccc_mask_svd_04, ccc_box_svd_04 = (
                FitModelPoints(
                    pred_dict["point_residue_logits"],
                    ca_coordinate,
                    pred_dict["coordinate"],
                    elements,
                    input_feature_dict["em_support_points"],
                    input_feature_dict["all_support_points"],
                    0.4,
                    input_feature_dict["dump_dir"],
                    pdb_id,
                    score_map=score_map,
                )
            )
            if coordinate_svd_04 is None:
                logger.info("FitModelPoints (0.4 threshold) returned None")
            fit_tracker.update(2, label="Model fitting (TEASER++)")
            coordinate_teaser, recall_score_teaser, ccc_mask_teaser, ccc_box_teaser = (
                FitModelPointsTeaser(
                    ca_coordinate,
                    pred_dict["coordinate"],
                    elements,
                    input_feature_dict["all_support_points"],
                    score_map=score_map,
                )
            )
            del score_map
            if coordinate_teaser is None:
                logger.info("FitModelPointsTeaser returned None")
        fit_results = {
            "svd_0.8": (
                coordinate_svd_08,
                recall_score_svd_08,
                ccc_mask_svd_08,
                ccc_box_svd_08,
            ),
            "svd_0.4": (
                coordinate_svd_04,
                recall_score_svd_04,
                ccc_mask_svd_04,
                ccc_box_svd_04,
            ),
            "teaser": (
                coordinate_teaser,
                recall_score_teaser,
                ccc_mask_teaser,
                ccc_box_teaser,
            ),
        }
        pred_dict["coordinate_vesper"] = None
        use_vesper = not any(
            sum(recall) > 0 and coords is not None
            for coords, recall, _, _ in fit_results.values()
        )
        if use_vesper:
            fit_tracker.update(
                3,
                label="Model fitting (VESPER)",
                total=(fit_tracker.total or 3) + 1,
            )
            contour_level = input_feature_dict.get("contour_level")
            if contour_level is None:
                raise ValueError(f"VESPER requires a map contour level for {pdb_id}")
            contour_level = float(contour_level)
            if not math.isfinite(contour_level):
                raise ValueError(
                    f"VESPER requires a finite map contour level for {pdb_id}"
                )
            try:
                coords, recall, ccc_mask, ccc_box = FitModelVESPER(
                    all_atom=pred_dict["coordinate"],
                    atom_array=input_feature_dict["atom_array"],
                    entity_poly_type=input_feature_dict["entity_poly_type"],
                    pdb_id=pdb_id,
                    contour_level=contour_level,
                    support_points=input_feature_dict["all_support_points"],
                    map_path=input_feature_dict.get("map_path", None),
                    resolution_map=input_feature_dict.get("resolution", None),
                    contour_level_map=contour_level,
                )
                if coords is not None:
                    pred_dict["vesper_sample_valid"] = [
                        math.isfinite(score) for score in recall
                    ]
                    fit_results["vesper"] = (coords, recall, ccc_mask, ccc_box)
            except Exception as e:
                logger.error(f"Error in FitModelVESPER: {e}")
        fit_done = 4 if use_vesper else 3

        candidates = []
        score_rows = []
        for method, (coords, recall, ccc_mask, ccc_box) in fit_results.items():
            pred_dict[f"coordinate_{method}"] = coords
            if coords is None and method == "vesper":
                continue
            write_scores = method == "vesper" or sum(recall) > 0
            for sample_idx, penalty in enumerate(num_big_distances):
                if (
                    method == "vesper"
                    and not pred_dict["vesper_sample_valid"][sample_idx]
                ):
                    continue
                score = recall[sample_idx] + ccc_mask[sample_idx] - penalty
                if coords is not None and (not use_vesper or method == "vesper"):
                    candidates.append((method, sample_idx, score))
                if write_scores:
                    score_rows.append(
                        f"{pdb_id},{sample_idx},{method},{recall[sample_idx]},"
                        f"{ccc_mask[sample_idx]},{ccc_box[sample_idx]},{penalty},{score}\n"
                    )

        coordinate_superimposed = pred_dict["coordinate"].clone()
        superimposed_fits = [
            {"method": None, "sample_idx": idx, "score": None}
            for idx in range(N_sample)
        ]
        for rank, (method, sample_idx, score) in enumerate(
            sorted(candidates, key=lambda fit: fit[2], reverse=True)[:N_sample]
        ):
            coordinate_superimposed[rank] = pred_dict[f"coordinate_{method}"][
                sample_idx
            ]
            superimposed_fits[rank] = {
                "method": method,
                "sample_idx": sample_idx,
                "score": float(score),
            }
        pred_dict["coordinate_superimposed"] = coordinate_superimposed
        pred_dict["superimposed_fits"] = superimposed_fits

        output_dir = f"{input_feature_dict['dump_dir']}/saved_data"
        os.makedirs(output_dir, exist_ok=True)
        score_path = f"{output_dir}/scores.csv"
        with open(score_path, "a") as f:
            if f.tell() == 0:
                f.write(
                    "pdb_id,sample_idx,method,recall,ccc_mask,ccc_box,num_dist_over_4,recall_ccmask_ca\n"
                )
            f.writelines(score_rows)

        output_dict = {}
        output_dict["ca_mask"] = ca_mask
        output_dict["pred_all_coordinate"] = pred_dict["coordinate"]
        output_dict["em_support_points"] = input_feature_dict["em_support_points"]
        output_dict["all_support_points"] = input_feature_dict["all_support_points"]
        output_dict["point_residue_logits"] = pred_dict["point_residue_logits"]
        torch.save(output_dict, f"{output_dir}/output_dict_{pdb_id}.pt")

        # Free fitting-related locals and output_dict (already saved to disk)
        del output_dict, ca_coordinate, ca_mask
        del coordinate_svd_08, coordinate_svd_04, coordinate_teaser
        del coordinate_superimposed

        if not self.use_confidence_head:
            fit_tracker.finish(label="Model fitting complete")
            step_end = time.time()
            time_tracker["fitting"] = step_end - step_diffusion
            time_tracker["model_forward"] = step_end - step_st
            logger.info("Model fitting done in {:.1f}s.", time_tracker["fitting"])
            self._reload_trunk(trunk_device)
            return pred_dict, log_dict, time_tracker

        # Offload modules not needed by confidence head to CPU
        self.diffusion_module.to("cpu")
        self.distogram_head.to("cpu")
        self.point_residue_head.to("cpu")
        self.point_noise_head.to("cpu")
        torch.cuda.empty_cache()

        # Confidence logits
        step_fitting = time.time()
        fit_tracker.update(fit_done, label="Running confidence head")
        logger.info(
            f"Model fitting done in {step_fitting - step_diffusion:.1f}s. Running confidence head..."
        )
        with record_function("confidence_head"):
            (
                pred_dict["plddt"],
                pred_dict["pae"],
                pred_dict["pde"],
                pred_dict["resolved"],
            ) = self.run_confidence_head(
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s,
                z_trunk=z,
                pair_mask=None,
                x_pred_coords=pred_dict["coordinate"],
                use_lma=self.configs.use_lma,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        step_confidence = time.time()
        time_tracker.update({"confidence": step_confidence - step_fitting})
        time_tracker.update({"model_forward": time.time() - step_st})
        logger.info(
            f"Confidence head done in {step_confidence - step_fitting:.1f}s. "
            f"Total model forward: {time.time() - step_st:.1f}s "
            f"(empairformer={time_tracker['empairformer']:.1f}s, "
            f"diffusion={time_tracker['diffusion']:.1f}s, "
            f"fitting={step_fitting - step_diffusion:.1f}s, "
            f"confidence={time_tracker['confidence']:.1f}s)"
        )

        # Summary Confidence & Full Data
        pred_dict["summary_confidence"], pred_dict["full_data"] = (
            sample_confidence.compute_full_data_and_summary(
                configs=self.configs,
                pae_logits=pred_dict["pae"],
                plddt_logits=pred_dict["plddt"],
                pde_logits=pred_dict["pde"],
                contact_probs=pred_dict.get(
                    "per_sample_contact_probs", pred_dict["contact_probs"]
                ),
                token_asym_id=input_feature_dict["asym_id"],
                token_has_frame=input_feature_dict["has_frame"],
                atom_coordinate=pred_dict["coordinate"],
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                atom_is_polymer=1 - input_feature_dict["is_ligand"],
                N_recycle=N_cycle,
                interested_atom_mask=None,
                return_full_data=True,
                mol_id=None,
                elements_one_hot=None,
            )
        )

        # Reload all offloaded modules back to GPU for next model seed / next batch.
        self._reload_trunk(trunk_device)
        if not inplace_safe:
            self.diffusion_module.to(trunk_device)
        self.distogram_head.to(trunk_device)
        self.point_residue_head.to(trunk_device)
        self.point_noise_head.to(trunk_device)

        fit_tracker.finish(label="Model fitting and confidence complete")
        return pred_dict, log_dict, time_tracker

    def forward(
        self,
        input_feature_dict: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Forward pass of the CryoZeta model (inference only).

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
                Prediction, log, and time dictionaries.
        """
        inplace_safe = not (self.training or torch.is_grad_enabled())
        chunk_size = self.configs.infer_setting.chunk_size if inplace_safe else None

        pred_dict, log_dict, time_tracker = self.main_inference_loop(
            input_feature_dict=input_feature_dict,
            N_cycle=self.N_cycle,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            N_model_seed=self.N_model_seed,
        )
        log_dict.update({"time": time_tracker})

        return pred_dict, log_dict, time_tracker

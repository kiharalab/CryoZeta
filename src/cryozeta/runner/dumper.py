# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Modifications Copyright 2026 KiharaLab, Purdue University.
#
# This file is included in a GPLv3-licensed project. The original
# code remains under Apache-2.0; the combined work is distributed
# under GPLv3.

import json
import os
from pathlib import Path

import numpy as np
import torch
from biotite.structure import AtomArray
from loguru import logger

from cryozeta.data.utils import save_structure_cif
from cryozeta.utils.progress import ProgressTracker


def _map_values_to_list(data: dict, recursive: bool = True) -> dict:
    """Convert tensor and array values in a dictionary to JSON-serializable lists."""
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.bfloat16:
                v = v.float()
            data[k] = v.cpu().numpy().tolist()
        elif isinstance(v, np.ndarray):
            data[k] = v.tolist()
        elif isinstance(v, dict) and recursive:
            data[k] = _map_values_to_list(v, recursive)
    return data


def _round_values(data: dict, recursive: bool = True) -> dict:
    """Round tensor, array, and list values in a dictionary to two decimal places."""
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.bfloat16:
                v = v.float()
            data[k] = np.round(v.cpu().numpy(), 2)
        elif isinstance(v, np.ndarray):
            data[k] = np.round(v, 2)
        elif isinstance(v, list):
            data[k] = list(np.round(np.array(v), 2))
        elif isinstance(v, dict) and recursive:
            data[k] = _round_values(v, recursive)
    return data


def save_json(data: dict, output_fpath: str | Path, indent: int | None = 4) -> None:
    """Save a dictionary containing tensors or arrays to a JSON file."""
    data_json = _map_values_to_list(data.copy())
    with open(output_fpath, "w") as f:
        if indent is not None:
            json.dump(data_json, f, indent=indent)
        else:
            json.dump(data_json, f)


def get_clean_full_confidence(full_confidence_dict: dict) -> dict:
    """
    Clean and format the full confidence dictionary by removing unnecessary keys and rounding values.

    Args:
        full_confidence_dict (dict): The dictionary containing full confidence data.

    Returns:
        dict: The cleaned and formatted dictionary.
    """
    # Remove atom_coordinate
    full_confidence_dict.pop("atom_coordinate")
    # Remove atom_is_polymer
    full_confidence_dict.pop("atom_is_polymer")
    # Keep two decimal places
    full_confidence_dict = _round_values(full_confidence_dict)
    return full_confidence_dict


_COORD_TYPE_MAP = {
    "coordinate": None,
    "coordinate_teaser": "teaser",
    "coordinate_svd_0.8": "svd",
    "coordinate_svd_0.4": "svd_0.4",
    "coordinate_vesper": "vesper",
    "coordinate_superimposed": "superimposed",
}

# full_data keys indexed along the atom dimension
_ATOM_LEVEL_FULL_DATA_KEYS = ("atom_plddt", "atom_is_polymer", "atom_coordinate")
# full_data keys indexed along the token dimension (vector entries)
_TOKEN_LEVEL_FULL_DATA_KEYS = ("token_has_frame", "token_asym_id")
# full_data keys indexed along both token dimensions (matrix entries)
_TOKEN_PAIR_FULL_DATA_KEYS = ("token_pair_pde", "token_pair_pae", "contact_probs")


def filter_full_data_by_atoms(full_data: dict, atom_keep_mask: np.ndarray) -> dict:
    """Filter a per-sample full_data dict to the kept atoms.

    Atom-level entries are indexed by the keep mask.  Tokens that lose all of
    their atoms are dropped from the token-level entries and
    ``atom_to_token_idx`` is remapped to the new token indexing.  Tensors are
    moved to CPU.

    Args:
        full_data: Per-sample full_data dict (tensors without a batch dim).
        atom_keep_mask: Boolean numpy array of shape ``(N_atom,)``.

    Returns:
        A new dict with filtered entries.
    """
    full_data = {
        key: value.cpu() if hasattr(value, "cpu") else value
        for key, value in full_data.items()
    }
    keep_atom = torch.from_numpy(atom_keep_mask)
    atom_to_token_idx = full_data["atom_to_token_idx"]
    keep_token = torch.zeros(int(atom_to_token_idx.max().item()) + 1, dtype=torch.bool)
    keep_token[atom_to_token_idx[keep_atom].long()] = True
    token_remap = torch.cumsum(keep_token.long(), dim=0) - 1

    filtered = {}
    for key, value in full_data.items():
        if key in _ATOM_LEVEL_FULL_DATA_KEYS:
            filtered[key] = value[keep_atom]
        elif key == "atom_to_token_idx":
            filtered[key] = token_remap[value[keep_atom].long()]
        elif key in _TOKEN_LEVEL_FULL_DATA_KEYS:
            filtered[key] = value[keep_token]
        elif key in _TOKEN_PAIR_FULL_DATA_KEYS:
            filtered[key] = value[keep_token][:, keep_token]
        else:
            filtered[key] = value
    return filtered


class DataDumper:
    def __init__(
        self,
        base_dir: str,
        stage_name: str = "",
        need_atom_confidence: bool = False,
        atom_arrays_dir: str | None = None,
    ):
        self.base_dir = base_dir
        self.stage_name = stage_name
        self.need_atom_confidence = need_atom_confidence
        self.atom_arrays_dir = atom_arrays_dir
        if self.atom_arrays_dir:
            os.makedirs(self.atom_arrays_dir, exist_ok=True)

    def dump(
        self,
        pdb_id: str,
        seed: int,
        pred_dict: dict,
        atom_array: AtomArray,
        entity_poly_type: dict[str, str],
        atom_masks: dict[str, list[np.ndarray]] | None = None,
    ):
        """
        Dump the predictions and related data to the specified directory.

        Output is organized as ``{base_dir}/{pdb_id}/{stage_name}/seed_{seed}/``.

        Args:
            pdb_id: Sample name.
            seed: Seed index.
            pred_dict: Model prediction dict.
            atom_array: Input AtomArray (one entry per atom).
            entity_poly_type: Entity-to-poly-type mapping.
            atom_masks: Optional masks keyed by coordinate output, in that
                output's sample order. Each mask indexes the original atoms.
        """
        dump_dir = self._get_dump_dir(pdb_id, seed)
        Path(dump_dir).mkdir(parents=True, exist_ok=True)

        self.dump_predictions(
            pred_dict=pred_dict,
            dump_dir=dump_dir,
            pdb_id=pdb_id,
            seed=seed,
            atom_array=atom_array,
            entity_poly_type=entity_poly_type,
            atom_masks=atom_masks,
        )

    def _get_dump_dir(self, sample_name: str, seed: int) -> str:
        """
        Generate the directory path for dumping data.

        Layout: ``{base_dir}/{sample_name}/{stage_name}/seed_{seed}``
        """
        dump_dir = os.path.join(
            self.base_dir, sample_name, self.stage_name, f"seed_{seed}"
        )
        return dump_dir

    def dump_predictions(
        self,
        pred_dict: dict,
        dump_dir: str,
        pdb_id: str,
        seed: int,
        atom_array: AtomArray,
        entity_poly_type: dict[str, str],
        atom_masks: dict[str, list[np.ndarray]] | None = None,
    ):
        """
        Dump raw predictions from the model:
            structure: Save the predicted coordinates as CIF files.
            confidence: Save the confidence data as JSON files.
        """
        ranking_scores = [
            summary["ranking_score"]
            for summary in pred_dict.get("summary_confidence", ())
        ]
        sorted_indices = list(range(pred_dict["coordinate"].shape[0]))
        if ranking_scores:
            sorted_indices.sort(key=ranking_scores.__getitem__, reverse=True)
        sample_priorities = ranking_scores or [-i for i in sorted_indices]

        fits = pred_dict.get("superimposed_fits")
        fit_indices = sorted_indices
        if fits is not None:
            # Unfitted fallback poses follow sample order when confidence is unavailable.
            fit_keys = [
                (
                    fit["score"] is not None,
                    fit["score"]
                    if fit["score"] is not None
                    else sample_priorities[fit["sample_idx"]],
                )
                for fit in fits
            ]
            fit_indices = sorted(
                range(len(fits)), key=fit_keys.__getitem__, reverse=True
            )

        coord_keys = (
            "coordinate",
            "coordinate_svd_0.8",
            "coordinate_svd_0.4",
            "coordinate_teaser",
            "coordinate_vesper",
            "coordinate_superimposed",
        )
        total_structures = sum(
            int(pred_dict[key].shape[0])
            for key in coord_keys
            if key in pred_dict and pred_dict[key] is not None
        )
        tracker = ProgressTracker(
            "export",
            total=total_structures,
            unit="structures",
            label=f"Exporting structures ({pdb_id})",
        )
        tracker.start(completed=0)

        for result in coord_keys:
            prediction_save_dir = os.path.join(
                dump_dir, result.replace("coordinate", "predictions")
            )
            result_masks = atom_masks.get(result) if atom_masks is not None else None
            if result in pred_dict and pred_dict[result] is not None:
                os.makedirs(prediction_save_dir, exist_ok=True)
                self._save_structure(
                    pred_coordinates=pred_dict[result],
                    prediction_save_dir=prediction_save_dir,
                    sample_name=pdb_id,
                    seed=seed,
                    atom_array=atom_array,
                    entity_poly_type=entity_poly_type,
                    sorted_indices=fit_indices
                    if result == "coordinate_superimposed"
                    else sorted_indices,
                    coord_type=_COORD_TYPE_MAP.get(result),
                    atom_masks=result_masks,
                    valid_samples=pred_dict.get("vesper_sample_valid")
                    if result == "coordinate_vesper"
                    else None,
                    progress_tracker=tracker,
                )
            if result == "coordinate" and ranking_scores:
                self._save_confidence(
                    data=pred_dict,
                    prediction_save_dir=prediction_save_dir,
                    sample_name=pdb_id,
                    sorted_indices=sorted_indices,
                    atom_masks=result_masks,
                )
        tracker.finish(label=f"Exported structures ({pdb_id})")

    def _save_structure(
        self,
        pred_coordinates: torch.Tensor,
        prediction_save_dir: str,
        sample_name: str,
        seed: int,
        atom_array: AtomArray,
        entity_poly_type: dict[str, str],
        sorted_indices: list[int] | None = None,
        coord_type: str | None = None,
        atom_masks: list[np.ndarray] | None = None,
        progress_tracker: ProgressTracker | None = None,
        valid_samples: list[bool] | None = None,
    ):
        assert atom_array is not None
        N_sample = pred_coordinates.shape[0]

        if self.atom_arrays_dir:
            npz_dir = self.atom_arrays_dir
            npz_prefix = f"{sample_name}_seed_{seed}"
        else:
            npz_dir = os.path.join(prediction_save_dir, "atom_arrays")
            os.makedirs(npz_dir, exist_ok=True)
            npz_prefix = sample_name

        if sorted_indices is None:
            sorted_indices = list(range(N_sample))

        suffix = f"_{coord_type}" if coord_type else ""
        kind = coord_type or "raw"

        for rank, idx in enumerate(sorted_indices):
            if valid_samples is not None and not valid_samples[idx]:
                if progress_tracker is not None:
                    progress_tracker.advance(1)
                continue
            sample_coords = pred_coordinates[idx]
            sample_atom_array = atom_array
            if atom_masks is not None:
                keep_mask = atom_masks[idx]
                if not keep_mask.any():
                    logger.warning(
                        f"{sample_name} sample {idx}: all atoms fall outside the "
                        f"density-support mask, skipping structure dump "
                        f"(coord_type={coord_type or 'coordinate'})"
                    )
                    if progress_tracker is not None:
                        progress_tracker.advance(
                            1,
                            label=(
                                f"Exporting {sample_name} "
                                f"({kind} {rank + 1}/{len(sorted_indices)})"
                            ),
                        )
                    continue
                keep_tensor = torch.from_numpy(keep_mask).to(sample_coords.device)
                sample_coords = sample_coords[keep_tensor]
                sample_atom_array = atom_array[keep_mask]

            output_fpath = os.path.join(
                prediction_save_dir, f"{sample_name}_sample_{rank}.cif"
            )
            save_structure_cif(
                atom_array=sample_atom_array,
                pred_coordinate=sample_coords,
                output_fpath=output_fpath,
                entity_poly_type=entity_poly_type,
                pdb_id=sample_name,
                pred_atom_array_npz_path=os.path.join(
                    npz_dir, f"{npz_prefix}_sample_{rank}{suffix}.npz"
                ),
            )
            if progress_tracker is not None:
                progress_tracker.advance(
                    1,
                    label=(
                        f"Exporting {sample_name} "
                        f"({kind} {rank + 1}/{len(sorted_indices)})"
                    ),
                )

    def _save_confidence(
        self,
        data: dict,
        prediction_save_dir: str,
        sample_name: str,
        sorted_indices: list[int] | None = None,
        atom_masks: list[np.ndarray] | None = None,
    ):
        N_sample = len(data["summary_confidence"])
        for idx in range(N_sample):
            if atom_masks is not None and not atom_masks[idx].any():
                continue
            if self.need_atom_confidence:
                full_data = data["full_data"][idx]
                if not full_data:
                    continue
                if atom_masks is not None:
                    full_data = filter_full_data_by_atoms(full_data, atom_masks[idx])
                data["full_data"][idx] = get_clean_full_confidence(full_data)

        if sorted_indices is None:
            sorted_indices = list(range(N_sample))

        for rank, idx in enumerate(sorted_indices):
            if atom_masks is not None and not atom_masks[idx].any():
                logger.warning(
                    f"{sample_name} sample {idx}: all atoms fall outside the "
                    "density-support mask, skipping confidence dump"
                )
                continue
            output_fpath = os.path.join(
                prediction_save_dir,
                f"{sample_name}_summary_confidence_sample_{rank}.json",
            )
            save_json(data["summary_confidence"][idx], output_fpath, indent=4)
            if self.need_atom_confidence:
                output_fpath = os.path.join(
                    prediction_save_dir,
                    f"{sample_name}_full_data_sample_{idx}.json",
                )
                save_json(data["full_data"][idx], output_fpath, indent=None)

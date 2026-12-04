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
import time
import traceback
import warnings
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from biotite.structure import AtomArray
from loguru import logger
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from cryozeta.configs.configs_inference import DEFAULT_SUPPORT_POINT_RATIO
from cryozeta.data.json_to_feature import SampleDictToFeatures
from cryozeta.data.msa_featurizer import InferenceMSAFeaturizer
from cryozeta.data.utils import data_type_transform, make_dummy_feature
from cryozeta.utils.distributed import DIST_WRAPPER
from cryozeta.utils.paths import resolve_asset_path

warnings.filterwarnings("ignore", module="biotite")


def _get_label_entity_id_to_asym_id_int(atom_array: AtomArray) -> dict[str, set[int]]:
    """Map each label_entity_id to its corresponding asym_id_int values."""
    entity_to_asym_id: dict[str, set[int]] = defaultdict(set)
    for atom in atom_array:
        entity_to_asym_id[atom.label_entity_id].add(atom.asym_id_int)
    return entity_to_asym_id


def _dict_to_tensor(feature_dict: dict) -> dict:
    """Convert non-tensor feature dictionary values to int64/float32 tensors."""
    for k, v in feature_dict.items():
        if not isinstance(v, torch.Tensor):
            dtype = feature_dict[k].dtype
            feature_dict[k] = torch.tensor(v)

            if dtype in [np.int64, np.int32]:
                feature_dict[k] = feature_dict[k].to(torch.int64)
            elif dtype in [np.float32, np.float64]:
                feature_dict[k] = feature_dict[k].to(torch.float32)

    return feature_dict


_JSON_PATH_KEYS = {
    "map_path",
    "em_file",
    "precomputed_msa_dir",
}


def _resolve_json_path(value: str, json_dir: Path) -> str:
    """Resolve a path from an inference JSON entry independent of cwd."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path.resolve())

    if path.parts and path.parts[0] == "assets":
        return str(resolve_asset_path(path))

    return str((json_dir / path).resolve())


def _normalize_json_paths(obj: Any, json_dir: Path) -> Any:
    """Recursively resolve path-like values inside loaded inference JSON data."""
    if isinstance(obj, dict):
        normalized = {}
        for key, value in obj.items():
            if key in _JSON_PATH_KEYS and isinstance(value, str) and value:
                normalized[key] = _resolve_json_path(value, json_dir)
            else:
                normalized[key] = _normalize_json_paths(value, json_dir)
        return normalized
    if isinstance(obj, list):
        return [_normalize_json_paths(item, json_dir) for item in obj]
    return obj


def get_inference_dataloader(
    configs: Any, skip_names: set[str] | None = None
) -> DataLoader:
    """
    Creates and returns a DataLoader for inference using the InferenceDataset.

    Args:
        configs: A configuration object containing the necessary parameters for the DataLoader.
        skip_names: Optional set of sample names to skip during featurization.

    Returns:
        A DataLoader object configured for inference.
    """
    if skip_names is None:
        skip_names = set()
    inference_dataset = InferenceDataset(
        input_json_path=configs.input_json_path,
        dump_dir=configs.dump_dir,
        use_msa=configs.use_msa,
        enable_rna_msa=configs.enable_rna_msa,
        em_file_dir=configs.em_file_dir,
        skip_names=skip_names,
        support_point_ratio=configs.support_point_ratio,
    )
    sampler = DistributedSampler(
        dataset=inference_dataset,
        num_replicas=DIST_WRAPPER.world_size,
        rank=DIST_WRAPPER.rank,
        shuffle=False,
    )
    dataloader = DataLoader(
        dataset=inference_dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=lambda batch: batch,
        num_workers=configs.num_workers,
    )
    return dataloader


class InferenceDataset(Dataset):
    def __init__(
        self,
        input_json_path: str,
        dump_dir: str,
        use_msa: bool = True,
        enable_rna_msa: bool = True,
        em_file_dir: str = "",
        skip_names: set[str] | None = None,
        *,
        support_point_ratio: float = DEFAULT_SUPPORT_POINT_RATIO,
    ) -> None:
        self.input_json_path = input_json_path
        self.dump_dir = dump_dir
        self.use_msa = use_msa
        self.enable_rna_msa = enable_rna_msa
        self.em_file_dir = em_file_dir
        self.support_point_ratio = support_point_ratio
        self.skip_names = skip_names if skip_names is not None else set()
        json_path = Path(self.input_json_path).expanduser().resolve()
        self.input_json_path = str(json_path)
        with open(json_path) as f:
            self.inputs = _normalize_json_paths(json.load(f), json_path.parent)

    def process_one(
        self,
        single_sample_dict: Mapping[str, Any],
    ) -> tuple[dict[str, torch.Tensor], AtomArray, dict[str, float]]:
        """
        Processes a single sample from the input JSON to generate features and statistics.

        Args:
            single_sample_dict: A dictionary containing the sample data.

        Returns:
            A tuple containing:
                - A dictionary of features.
                - An AtomArray object.
                - A dictionary of time tracking statistics.
        """
        # general features
        t0 = time.time()
        sample2feat = SampleDictToFeatures(
            single_sample_dict,
            em_file_dir=self.em_file_dir,
            support_point_ratio=self.support_point_ratio,
        )
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()
        features_dict["distogram_rep_atom_mask"] = torch.Tensor(
            atom_array.distogram_rep_atom_mask
        ).long()
        entity_poly_type = sample2feat.entity_poly_type
        t1 = time.time()

        # Msa features
        entity_to_asym_id = _get_label_entity_id_to_asym_id_int(atom_array)
        msa_features = (
            InferenceMSAFeaturizer.make_msa_feature(
                bioassembly=single_sample_dict["sequences"],
                entity_to_asym_id=entity_to_asym_id,
                token_array=token_array,
                atom_array=atom_array,
                enable_rna_msa=self.enable_rna_msa,
            )
            if self.use_msa
            else {}
        )

        # Make dummy features for not implemented features
        dummy_feats = ["template"]
        if len(msa_features) == 0:
            dummy_feats.append("msa")
        else:
            msa_features = _dict_to_tensor(msa_features)
            features_dict.update(msa_features)
        features_dict = make_dummy_feature(
            features_dict=features_dict,
            dummy_feats=dummy_feats,
        )

        # Transform to right data type
        feat = data_type_transform(feat_or_label_dict=features_dict)

        t2 = time.time()

        data = {}
        data["input_feature_dict"] = feat

        # Add dimension related items
        N_token = feat["token_index"].shape[0]
        N_atom = feat["atom_to_token_idx"].shape[0]
        N_msa = feat["msa"].shape[0]

        stats = {}
        for mol_type in ["ligand", "protein", "dna", "rna"]:
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            stats[f"{mol_type}/atom"] = int(mol_type_mask.sum(dim=-1).item())
            stats[f"{mol_type}/token"] = len(
                torch.unique(feat["atom_to_token_idx"][mol_type_mask])
            )

        N_asym = len(torch.unique(data["input_feature_dict"]["asym_id"]))
        data.update(
            {
                "N_asym": torch.tensor([N_asym]),
                "N_token": torch.tensor([N_token]),
                "N_atom": torch.tensor([N_atom]),
                "N_msa": torch.tensor([N_msa]),
            }
        )

        def formatted_key(key):
            type_, unit = key.split("/")
            if type_ == "protein":
                type_ = "prot"
            elif type_ == "ligand":
                type_ = "lig"
            else:
                pass
            return f"N_{type_}_{unit}"

        data.update(
            {
                formatted_key(k): torch.tensor([stats[k]])
                for k in [
                    "protein/atom",
                    "ligand/atom",
                    "dna/atom",
                    "rna/atom",
                    "protein/token",
                    "ligand/token",
                    "dna/token",
                    "rna/token",
                ]
            }
        )
        data.update({"entity_poly_type": entity_poly_type})
        t3 = time.time()
        time_tracker = {
            "crop": t1 - t0,
            "featurizer": t2 - t1,
            "added_feature": t3 - t2,
        }

        return data, atom_array, time_tracker

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], AtomArray, str]:
        try:
            single_sample_dict = self.inputs[index]
            sample_name = single_sample_dict["name"]

            # Skip featurization for entries in skip list
            if sample_name in self.skip_names:
                logger.info(f"Skipping featurization for {sample_name} (in skip list)")
                data, atom_array = {}, None
                error_message = ""
            else:
                logger.info(f"Featurizing {sample_name}...")
                data, atom_array, _ = self.process_one(
                    single_sample_dict=single_sample_dict
                )
                error_message = ""
        except Exception as e:
            data, atom_array = {}, None
            error_message = f"{e}:\n{traceback.format_exc()}"
            logger.info(f"Error {error_message}...")
        data["sample_name"] = single_sample_dict["name"]
        data["sample_index"] = index
        return data, atom_array, error_message

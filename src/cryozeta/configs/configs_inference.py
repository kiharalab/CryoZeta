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

# pylint: disable=C0114
from cryozeta.configs.extend_types import (
    DefaultNoneWithType,
    ListValue,
    RequiredValue,
)

DEFAULT_SUPPORT_POINT_RATIO = 0.9

inference_configs = {
    "seeds": ListValue([101]),
    "dump_dir": "./output",
    "need_atom_confidence": False,
    "input_json_path": RequiredValue(str),
    "load_checkpoint_path": RequiredValue(str),
    "num_workers": 0,
    "support_point_ratio": DEFAULT_SUPPORT_POINT_RATIO,
    "use_msa": True,
    "enable_rna_msa": True,
    "overwrite": False,
    # Opt-in visualization export: write non-pickle mmCIF files for the actual
    # selected and detected EM support points alongside dumped structures.
    "export_support_points": False,
    "allow_empty_interpolation": False,
    # Density-support mask filtering: build a mask from the experimental map
    # (author-recommended contour level seed + Gaussian blur + Li re-threshold)
    # and exclude predicted residues outside the mask from the saved structures.
    "use_mask_filter": False,
    "mask_filter_sigma": 5.0,
    "mask_filter_min_component_size": 1024,
    # Explicit contour level override in the map's native intensity scale.
    # When None, the per-entry "contour_level" from the input JSON is used;
    # if that is also missing, positive density seeds the mask instead.
    "mask_filter_contour_level": DefaultNoneWithType(float),
}

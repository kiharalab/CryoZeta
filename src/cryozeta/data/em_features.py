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

"""Cryo-EM support-point loading, sampling, and pair-feature construction.

Handles loading pre-processed EM detection outputs (``.pt`` files), support
point thinning/cropping, and constructing point-pair and point-residue pair
representations used by the model.
"""

import dataclasses
import os
from collections.abc import MutableMapping

import numpy as np
import torch
from loguru import logger

from cryozeta.configs.configs_base import configs as configs_base

# ---------------------------------------------------------------------------
# Type aliases & constants
# ---------------------------------------------------------------------------
FeatureDict = MutableMapping[str, np.ndarray]

_MANIFOLD_MIN_BIN = 2.3125
_MANIFOLD_MAX_BIN = 21.6875
_MANIFOLD_BINS = 50

# Cropping thresholds for support-point selection around ground-truth CA atoms
CROP_DISTANCE_THRESHOLD = 5.0  # Angstroms
MIN_SUPPORT_POINTS = 17
MAX_SUPPORT_POINTS = 200

# Residue feature dimensions
NUM_PROTEIN_AA = 20
NUM_ALL_AA = 28  # 20 protein + 4 DNA + 4 RNA


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------
def make_one_hot(x: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer tensor to one-hot encoding."""
    x_one_hot = torch.zeros(*x.shape, num_classes, device=x.device)
    x_one_hot.scatter_(-1, x.unsqueeze(-1), 1)
    return x_one_hot


def manifold_connection(
    assign_conf: torch.Tensor, num_clust: int | None = None
) -> torch.Tensor:
    """Create binary connectivity matrix for points in the same cluster."""
    assign_onehot = make_one_hot(assign_conf, num_clust)
    return torch.matmul(assign_onehot, assign_onehot.T)


def _distance_bin_indices(
    distance: torch.Tensor, min_bin: float, max_bin: float, no_bins: int
) -> torch.Tensor:
    boundaries = torch.linspace(min_bin, max_bin, no_bins - 1)
    # Nonnegative, ascending distance thresholds keep linspace ordered.
    if not 0 <= min_bin <= max_bin <= torch.finfo(boundaries.dtype).max:
        return torch.sum(distance[..., None] > boundaries, dim=-1)

    # A value equal to a boundary belongs in the lower bin. A NaN compares
    # false against every boundary, so restore bin zero after bucketizing.
    indices = torch.bucketize(distance.contiguous(), boundaries, right=False)
    if distance.is_floating_point():
        indices.masked_fill_(distance.isnan(), 0)
    return indices


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos) -> np.ndarray:
    """Generate 1D sinusoidal positional embeddings.

    Reference: https://github.com/facebookresearch/mae/blob/efb2a8062c206524e35e47d04501ed4f544c0ae8/util/pos_embed.py#L49C1-L49C1
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


def PointPairRepresentationEmbedding(
    Q,
    M_conf,
    p,
    assign_conf,
    num_clust,
    ca_prob,
    eps=1e-9,
    min_bin=2.3125,
    max_bin=21.6875,
    no_bins=39,
    use_interpolate_confidence=True,
):
    """Create point pair representation embedding.

    Returns:
        Point pair features of shape:
        - (p, p, 114) if use_interpolate_confidence=True
        - (p, p, 99) if use_interpolate_confidence=False
    """
    if use_interpolate_confidence:
        w_point = torch.zeros(p, p, 114)  # 3 + 39 + 21 + 50 + 1
    else:
        w_point = torch.zeros(p, p, 99)  # 3 + 39 + 6 + 50 + 1

    # Orientation feature: normalized pairwise differences (3D)
    orientation = Q[:, None, :] - Q[None, :, :]
    norm = torch.norm(torch.abs(orientation) + eps, dim=-1, keepdim=True)
    w_point[:, :, 0:3] = orientation / norm

    # Distance feature: binned pairwise distances (39D)
    distance = torch.cdist(Q, Q)
    distance_bins = _distance_bin_indices(distance, min_bin, max_bin, no_bins)
    if no_bins == 39:
        w_point[:, :, 3:42].scatter_(-1, distance_bins.unsqueeze(-1), 1)
    else:
        w_point[:, :, 3:42] = make_one_hot(distance_bins, no_bins)

    # Confidence feature: endpoint confidence values (6D)
    w_point[:, :, 42:45] = ca_prob[None, :, :]
    w_point[:, :, 45:48] = ca_prob[:, None, :]

    if use_interpolate_confidence:
        # Interpolated confidence (15D)
        w_point[:, :, 48:63] = M_conf.view(p, p, 15)
        manifold_start = 63
    else:
        manifold_start = 48

    # High-resolution manifold bins use the original pairwise distances.
    manifold_end = manifold_start + _MANIFOLD_BINS
    manifold_bins = _distance_bin_indices(
        distance, _MANIFOLD_MIN_BIN, _MANIFOLD_MAX_BIN, _MANIFOLD_BINS
    )
    w_point[:, :, manifold_start:manifold_end].scatter_(
        -1, manifold_bins.unsqueeze(-1), 1
    )
    w_point[:, :, manifold_end] = manifold_connection(assign_conf, num_clust)

    return w_point


def pointResiduePairRepresentationEmbedding(aatype, asym_ids, Q, A_conf, p, r):
    """Create point-to-residue pair representation embedding.

    Returns:
        Point-residue features of shape (p, r, 125)
        Components: 32 (aa type) + 28 (confidence) + 64 (pos encoding) + 1
    """
    x = torch.zeros(p, r, 32 + 28 + 64 + 1)

    # Amino acid features (32D)
    x[:, :, 0:32] = aatype

    # Confidence features (28D)
    x[:, :, 32:60] = A_conf.unsqueeze(1)

    # Sinusoidal positional encoding (64D)
    pos_emd = get_1d_sincos_pos_embed_from_grid(64, asym_ids)
    x[:, :, 60:124] = torch.tensor(pos_emd)

    # Affinity feature placeholder (1D) - set to 1 after second recycle
    # x[:, :, 124] remains 0 (initialized)

    return x


# ---------------------------------------------------------------------------
# Data container & loading
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class MrcObject:
    """Container for pre-processed cryo-EM detection output."""

    file_id: str
    ca_data: torch.Tensor
    aa_data: torch.Tensor
    cluster: torch.Tensor
    ca_prob: torch.Tensor
    interpolate_confidence: torch.Tensor | None = None


def load_detection_pt(
    file_id: str,
    n_supportpoints: int,
    em_file: str,
) -> FeatureDict:
    """Load a pre-processed EM detection ``.pt`` file and return sampled EM features."""
    if not os.path.exists(em_file):
        em_file = em_file.replace("emd_", "")
    if not os.path.exists(em_file):
        raise ValueError(f"Corresponding map file not found: {em_file}")

    mrc_data = torch.load(em_file, weights_only=False)
    # Expected keys: emdb_id, main_atom_coords, main_atom_probs,
    #                res_features, cluster_ids, interpolate_confidence

    ca_label = torch.tensor(mrc_data["main_atom_coords"])  # (N, 3)

    has_interp = (
        "interpolate_confidence" in mrc_data
        and mrc_data["interpolate_confidence"] is not None
    )
    logger.info(f"has_interpolate_confidence: {has_interp}")

    # Use all features: 20 protein + 4 DNA + 4 RNA
    aa_label = mrc_data["res_features"]  # (N, 28)
    ca_prob = mrc_data["main_atom_probs"]  # (N, 3)
    inter_confidence = (
        mrc_data["interpolate_confidence"]  # (N, N, 5, 3)
        if has_interp
        else None
    )

    cluster_id = mrc_data["cluster_ids"]  # (N,)

    mrc_object = MrcObject(
        file_id=file_id,
        ca_data=ca_label,
        aa_data=aa_label,
        cluster=cluster_id,
        interpolate_confidence=inter_confidence,
        ca_prob=ca_prob,
    )

    return make_em_features(mrc_object, n_supportpoints)


# ---------------------------------------------------------------------------
# Feature construction helpers
# ---------------------------------------------------------------------------
def make_seq_mask(protein: FeatureDict) -> FeatureDict:
    """Add ``seq_mask`` and ``pair_mask`` entries to *protein*."""
    seq_mask = torch.ones(protein["restype"].shape[0], dtype=torch.float32)
    pair_mask = (seq_mask[..., None] * seq_mask[..., None, :]).to(torch.bfloat16)

    protein["seq_mask"] = seq_mask
    protein["pair_mask"] = pair_mask
    return protein


def sample_support_points(
    points: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Thin support points by randomly dropping one point from each closest pair.

    Return the selected points and a Boolean mask aligned with the input.
    """
    distances = torch.cdist(points, points, p=2)
    distances.fill_diagonal_(float("inf"))
    pairs = torch.argsort(distances.flatten(), stable=True)
    size = points.size(0)
    mask = torch.ones(size, dtype=torch.bool)
    cursor = 0
    remaining = size
    while remaining > count:
        left, right = divmod(pairs[cursor].item(), size)
        cursor += 1
        if mask[left] and mask[right]:
            drop_left = torch.randint(0, 2, (1,)).item() == 0
            mask[left if drop_left else right] = False
            remaining -= 1

    return points[mask], mask


def make_em_features(
    mrc: MrcObject,
    n_supportpoints: int,
) -> FeatureDict:
    """Sample support points from *mrc* and build a feature dictionary."""
    if n_supportpoints == -1 or mrc.ca_data.size(0) <= n_supportpoints:
        support_points = mrc.ca_data
        mask = slice(None)
    else:
        support_points, mask = sample_support_points(mrc.ca_data, n_supportpoints)
    logger.info(
        "EM support points: {} selected from {} detected",
        support_points.size(0),
        mrc.ca_data.size(0),
    )

    features: FeatureDict = {
        "cluster": mrc.cluster[mask],
        "em_support_points": support_points,
        "all_support_points": mrc.ca_data,
        "aa_feature": mrc.aa_data[mask],
        "ca_prob": mrc.ca_prob[mask],
    }
    if mrc.interpolate_confidence is not None:
        features["interpolate_confidence"] = mrc.interpolate_confidence[mask, ...][
            :, mask, ...
        ]
    return features


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------
def _apply_index_selection(
    indices: torch.Tensor,
    support_points: torch.Tensor,
    m_conf: torch.Tensor | None,
    cluster: torch.Tensor,
    ca_prob: torch.Tensor,
    aa_feature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select a subset of support points (and associated tensors) by index."""
    sel_mconf = m_conf[indices][:, indices] if m_conf is not None else None
    return (
        support_points[indices],
        sel_mconf,
        cluster[indices],
        ca_prob[indices],
        aa_feature[indices],
    )


def crop_cryoem_map(
    support_points: torch.Tensor,
    ca: torch.Tensor,
    m_conf: torch.Tensor | None,
    cluster: torch.Tensor,
    ca_prob: torch.Tensor,
    aa_feature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop support points to the neighbourhood of ground-truth CA atoms."""
    logger.debug(
        f"support_points: {support_points.size()} | ca: {ca.size()} | preselect: {support_points.size(0)}",
    )

    cdist = torch.cdist(support_points, ca, p=2)
    has_nearby_ca = (cdist < CROP_DISTANCE_THRESHOLD).any(dim=-1)  # (P,)

    cropped_sp = support_points[has_nearby_ca]
    cropped_mconf = (
        m_conf[has_nearby_ca][:, has_nearby_ca] if m_conf is not None else None
    )
    cropped_cluster = cluster[has_nearby_ca]
    cropped_ca_prob = ca_prob[has_nearby_ca]
    cropped_aa = aa_feature[has_nearby_ca]

    n_selected = cropped_sp.size(0)
    logger.debug(f"postselect: {n_selected}")

    # Too few points — fall back to the first MIN_SUPPORT_POINTS uncropped
    if n_selected < MIN_SUPPORT_POINTS:
        logger.warning(
            f"Only {n_selected} support points after cropping; falling back to first {MIN_SUPPORT_POINTS}.",
            n_selected,
            MIN_SUPPORT_POINTS,
        )
        n = MIN_SUPPORT_POINTS
        fallback_mconf = m_conf[:n, :n, ...] if m_conf is not None else None
        return (
            support_points[:n],
            fallback_mconf,
            cluster[:n],
            ca_prob[:n],
            aa_feature[:n],
        )

    # Too many points — randomly subsample
    if n_selected > MAX_SUPPORT_POINTS:
        logger.debug(
            f"Too many support points ({n_selected}); subsampling to {MAX_SUPPORT_POINTS}.",
        )
        idx = torch.randperm(n_selected)[:MAX_SUPPORT_POINTS]
        return _apply_index_selection(
            idx,
            cropped_sp,
            cropped_mconf,
            cropped_cluster,
            cropped_ca_prob,
            cropped_aa,
        )

    return cropped_sp, cropped_mconf, cropped_cluster, cropped_ca_prob, cropped_aa


# ---------------------------------------------------------------------------
# Point-pair and point-residue pair representations
# ---------------------------------------------------------------------------
def get_pointpair(
    protein: FeatureDict,
    token_array,
    atom_array,
) -> FeatureDict:
    """Build the point-pair representation and attach it to *protein*."""
    ca = None
    if "template_all_atom_positions" in protein:
        centre_atom_indices = token_array.get_annotation("centre_atom_index")
        ca = torch.tensor(atom_array.coord[centre_atom_indices])

    support_points = protein["em_support_points"]
    m_conf = protein.get("interpolate_confidence", None)
    cluster = protein["cluster"]
    ca_prob = protein["ca_prob"]
    aa_feature = protein["aa_feature"]

    # Crop the cryo-EM map around ground-truth CA positions
    if ca is not None:
        support_points, m_conf, cluster, ca_prob, aa_feature = crop_cryoem_map(
            support_points,
            ca,
            m_conf,
            cluster,
            ca_prob,
            aa_feature,
        )

    _unique_coords, inverse_indices = torch.unique(cluster, dim=0, return_inverse=True)

    p = support_points.size(0)

    w_point = PointPairRepresentationEmbedding(
        support_points,
        m_conf,
        p,
        inverse_indices,
        _unique_coords.size(0),
        ca_prob,
        use_interpolate_confidence=configs_base["use_interpolation"],
    )

    protein["p"] = w_point
    protein["em_support_points"] = support_points
    protein["em_nsup"] = torch.tensor([p])
    protein["cropped_aa"] = aa_feature

    # Clean up intermediate keys no longer needed
    for key in ("interpolate_confidence", "cluster", "ca_prob", "aa_feature"):
        protein.pop(key, None)

    return protein


def get_pointresiduepair(protein: FeatureDict) -> FeatureDict:
    """Build the point-residue pair representation and attach it to *protein*."""
    Q = protein["em_support_points"]
    p = int(protein["em_nsup"][0])
    resi = protein["seq_mask"].size(0)
    tmp_A_conf = protein["cropped_aa"]

    # 20 protein + 4 DNA + 4 RNA features
    A_conf = torch.zeros(p, NUM_ALL_AA)
    A_conf[:, :NUM_ALL_AA] = tmp_A_conf[:, :NUM_ALL_AA]

    asym_ids = protein["asym_id"]

    x = pointResiduePairRepresentationEmbedding(
        protein["restype"],
        asym_ids,
        Q,
        A_conf,
        p,
        resi,
    )
    protein["pz"] = x

    # Clean up intermediate keys
    del protein["cropped_aa"]
    del protein["em_nsup"]

    return protein

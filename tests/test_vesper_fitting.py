"""Checks for per-sample VESPER registration failures."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from loguru import logger
from vesper import api

from cryozeta.data import utils
from cryozeta.em import fitting
from cryozeta.runner import dumper


@pytest.mark.parametrize(
    ("bad_pose", "bad_ccc", "reason"),
    [
        ({"score": np.nan}, 0.5, "non-finite VESPER scores"),
        ({"translation": np.array([np.inf, 0, 0])}, 0.5, "non-finite VESPER transform"),
        ({}, np.nan, "non-finite VESPER fit metrics"),
    ],
)
def test_failed_vesper_sample_keeps_index_and_is_not_exported(
    monkeypatch, tmp_path, bad_pose, bad_ccc, reason
):
    pose = {
        "rotation": np.eye(3),
        "translation": np.array([4, 0, 0]),
        "score": 1,
        "fit_score": 2,
    }
    poses = iter([[pose | bad_pose], [pose]])
    monkeypatch.setattr(api, "fit", lambda *args, **kwargs: [next(poses)])
    ccc = iter([bad_ccc, 0.5] if not bad_pose else [0.5])
    monkeypatch.setattr(
        fitting, "MapScorer", lambda *args: lambda *_: (next(ccc), 0, 0.25, 0)
    )
    monkeypatch.setattr(
        utils,
        "save_atoms_to_cif",
        lambda *, output_cif_file, **_: Path(output_cif_file).touch(),
    )
    coordinates = torch.zeros(2, 1, 3)
    atoms = SimpleNamespace(element=np.array(["C"]))
    messages = []
    handler = logger.add(lambda message: messages.append(str(message)))
    try:
        fitted, recall, ccc_mask, ccc_box = fitting.FitModelVESPER(
            coordinates,
            atoms,
            {},
            "sample",
            0.105,
            output_dir=str(tmp_path),
            support_points=torch.tensor([[4.0, 0.0, 0.0]]),
            map_path="map.mrc",
        )
    finally:
        logger.remove(handler)

    assert any(f"Sample 0: VESPER fitting failed: {reason}" in msg for msg in messages)
    assert not any("Sample 0: VESPER fitting succeeded" in msg for msg in messages)
    assert any("Sample 1: VESPER fitting succeeded" in msg for msg in messages)
    assert np.isnan([recall[0], ccc_mask[0], ccc_box[0]]).all()
    assert (recall[1], ccc_mask[1], ccc_box[1]) == (1.0, 0.5, 0.25)
    torch.testing.assert_close(
        fitted, torch.tensor([[[0.0, 0.0, 0.0]], [[4.0, 0.0, 0.0]]])
    )

    written = []
    monkeypatch.setattr(
        dumper,
        "save_structure_cif",
        lambda *, pred_atom_array_npz_path, **_: written.append(
            Path(pred_atom_array_npz_path).name
        ),
    )
    writer = dumper.DataDumper(
        str(tmp_path / "outputs"), atom_arrays_dir=str(tmp_path / "arrays")
    )
    writer.dump(
        "sample",
        101,
        {
            "coordinate": coordinates,
            "coordinate_vesper": fitted,
            "vesper_sample_valid": np.isfinite(recall).tolist(),
        },
        atom_array=atoms,
        entity_poly_type={},
    )
    assert [name for name in written if name.endswith("_vesper.npz")] == [
        "sample_seed_101_sample_1_vesper.npz"
    ]


def test_vesper_reads_map_with_comma_in_path(monkeypatch, tmp_path):
    from vesper.cli import validate_ref_args

    reference = tmp_path / "map,version.mrc"
    reference.write_bytes(b"reference map")
    used_paths = []

    def fit(map_path, _target, **kwargs):
        used_paths.append(Path(map_path))
        paths, _, _ = validate_ref_args(map_path)
        (resolved,) = paths
        assert Path(resolved).samefile(reference)
        return [
            [
                dict(
                    rotation=np.eye(3),
                    translation=np.zeros(3),
                    score=1.0,
                    fit_score=1.0,
                )
            ]
        ]

    monkeypatch.setattr(api, "fit", fit)
    monkeypatch.setattr(fitting, "MapScorer", lambda *_: lambda *_: (0.5, 0, 0.25, 0))
    monkeypatch.setattr(
        utils,
        "save_atoms_to_cif",
        lambda *, output_cif_file, **_: Path(output_cif_file).touch(),
    )
    coordinates = torch.zeros(1, 1, 3)
    fitted, recall, ccc_mask, _ = fitting.FitModelVESPER(
        coordinates,
        SimpleNamespace(element=np.array(["C"])),
        {},
        "sample",
        0.105,
        output_dir=str(tmp_path),
        support_points=torch.zeros(1, 3),
        map_path=str(reference),
    )
    torch.testing.assert_close(fitted, coordinates)
    assert (recall, ccc_mask) == ([1.0], [0.5])
    (alias,) = used_paths
    assert alias != reference and not alias.is_symlink()
    assert reference.read_bytes() == b"reference map"

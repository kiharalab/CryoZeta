"""GPU-free tests for multi-chain staging and stage registration."""

import json
from pathlib import Path

import numpy as np
import pytest
from biotite.structure import AtomArray

from cryozeta.data.utils import save_atom_array_npz
from cryozeta.runner.cycle_predict import (
    build_arg_str,
    compare_registration_methods,
    extract_chains_sorted_by_length,
    generate_stage_json,
    get_sequence_length,
    get_stage_atomarray_npz,
    pack_chains_into_stages,
)


def test_stage_args_forward_precision_opt_ins(tmp_path):
    kwargs = dict(
        seeds="101",
        checkpoint=tmp_path / "ckpt.pt",
        dump_dir=tmp_path,
        input_json=tmp_path / "input.json",
        n_cycle=4,
        n_sample=5,
        n_step=20,
        num_dl_workers=1,
    )
    for enabled in ("false", "true"):
        args = build_arg_str(
            **kwargs,
            support_point_ratio=1.25,
            use_triton_msa_weighted_averaging=enabled,
            use_triton_pair_recycling=enabled,
        ).split()
        assert args[args.index("--support_point_ratio") + 1] == "1.25"
        for flag in ("use_triton_msa_weighted_averaging", "use_triton_pair_recycling"):
            assert args[args.index(f"--infer_setting.{flag}") + 1] == enabled
        for removed in (
            "triangle_attention_backend",
            "use_fpf_trimul",
            "use_biokernels_trimul",
            "use_triton_trimul",
            "use_triton_opm_projection",
            "use_tiled_opm_projection",
            "use_triton_point_residue",
            "use_triton_pair_bias",
            "use_triton_triangle_pair_bias",
        ):
            assert f"--infer_setting.{removed}" not in args


def _write_base_json(tmp_path: Path, sequences: list[dict], name: str = "9b0l") -> Path:
    base_json = tmp_path / "base.json"
    base_json.write_text(json.dumps([{"name": name, "sequences": sequences}]))
    return base_json


def _protein(length: int, count: int = 1) -> dict:
    return {"proteinChain": {"sequence": "A" * length, "count": count}}


def _dna(length: int) -> dict:
    return {"dnaSequence": {"sequence": "G" * length, "count": 1}}


def _rna(length: int) -> dict:
    return {"rnaSequence": {"sequence": "U" * length, "count": 1}}


def _stage_entities(stage: list[tuple[int, int, dict]]) -> list[tuple[int, int]]:
    return [(seq_idx, copy_idx) for seq_idx, copy_idx, _ in stage]


def _stage_residues(stage: list[tuple[int, int, dict]]) -> int:
    return sum(get_sequence_length(entry) for _, _, entry in stage)


def _write_9b0l_sequences(tmp_path: Path) -> Path:
    # 9b0l-like entry: protein 520, rna 247, dna 23/11/4 (805 residues total)
    return _write_base_json(
        tmp_path,
        [_dna(11), _protein(520), _dna(4), _dna(23), _rna(247)],
    )


def test_budget_600_packs_round_robin_across_entities(tmp_path):
    base_json = _write_9b0l_sequences(tmp_path)
    chains = extract_chains_sorted_by_length(base_json)
    stages = pack_chains_into_stages(chains, 600)

    assert len(stages) == 2
    assert all(_stage_residues(stage) <= 600 for stage in stages)
    # Round-robin takes one copy per entity first; the RNA strand (247) does
    # not fit after the protein (520), so it forms the second stage.
    assert _stage_entities(stages[0]) == [(1, 0), (3, 0), (0, 0), (2, 0)]
    assert _stage_residues(stages[0]) == 558
    assert _stage_entities(stages[1]) == [(4, 0)]
    assert _stage_residues(stages[1]) == 247


def test_default_budget_fits_whole_complex_in_one_stage(tmp_path):
    base_json = _write_9b0l_sequences(tmp_path)
    chains = extract_chains_sorted_by_length(base_json)
    stages = pack_chains_into_stages(chains, 2800)

    assert len(stages) == 1
    assert len(stages[0]) == 5
    assert _stage_residues(stages[0]) == 805


def test_homomultimer_copies_fill_stage_round_robin(tmp_path):
    # Chain A length 600 count=2 + chain B length 280 count=2
    base_json = _write_base_json(
        tmp_path, [_protein(600, count=2), _protein(280, count=2)], name="6n1q"
    )
    chains = extract_chains_sorted_by_length(base_json)

    # Budget 900: each stage holds one copy per entity.
    stages = pack_chains_into_stages(chains, 900)
    assert len(stages) == 2
    assert _stage_entities(stages[0]) == [(0, 0), (1, 0)]
    assert _stage_entities(stages[1]) == [(0, 1), (1, 1)]

    # Default budget: all four copies packed into a single stage.
    stages = pack_chains_into_stages(chains, 2800)
    assert len(stages) == 1
    assert _stage_entities(stages[0]) == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert _stage_residues(stages[0]) == 1760


def test_oversized_chain_gets_its_own_stage(tmp_path):
    base_json = _write_base_json(tmp_path, [_protein(3000), _protein(100)], name="big")
    chains = extract_chains_sorted_by_length(base_json)
    stages = pack_chains_into_stages(chains, 2800)

    assert len(stages) == 2
    assert _stage_entities(stages[0]) == [(1, 0)]
    assert _stage_entities(stages[1]) == [(0, 0)]


def test_generate_stage_json_writes_multiple_sequences(tmp_path):
    base_json = _write_9b0l_sequences(tmp_path)
    chains = extract_chains_sorted_by_length(base_json)
    stages = pack_chains_into_stages(chains, 2800)

    em_pt = tmp_path / "em.pt"
    em_pt.write_bytes(b"")
    json_path, stage_name = generate_stage_json(
        base_json=base_json,
        seq_entries=[entry for _, _, entry in stages[0]],
        stage_index=1,
        out_dir=tmp_path / "stage_jsons",
        em_pt=em_pt,
    )

    assert stage_name == "9b0l_stage_1"
    data = json.loads(json_path.read_text())
    assert len(data) == 1
    assert len(data[0]["sequences"]) == 5
    assert all(
        entry[chain_type]["count"] == 1
        for entry in data[0]["sequences"]
        for chain_type in entry
    )
    assert data[0]["em_file"] == str(em_pt.resolve())


@pytest.mark.parametrize(
    ("positions", "selected"),
    [
        ({"vesper": 0}, "vesper"),
        ({"teaser": 10, "svd": 0}, "svd"),
        ({"teaser": 0, "svd": 0}, "teaser"),
        ({"teaser": 0, "svd": 10, "vesper": 0}, "teaser"),
        ({"teaser": 10, "svd": 10, "vesper": 0}, "vesper"),
        ({}, None),
    ],
)
def test_auto_registration_uses_best_query_recall(tmp_path, positions, selected):
    kwargs = dict(
        atom_arrays_dir=tmp_path, stage_name="target_stage_1", seed=101, sample_index=0
    )
    for method, x in positions.items():
        arr = AtomArray(1)
        arr.coord = np.array([[x, 0, 0]], dtype=np.float32)
        arr.atom_name = np.array(["C4'"])
        path = get_stage_atomarray_npz(**kwargs, coord_type=method)
        save_atom_array_npz(str(path), arr)

    support = np.zeros((1, 3))
    if selected is None:
        with pytest.raises(SystemExit) as error:
            compare_registration_methods(**kwargs, support_points=support)
        assert error.value.code == 1
    else:
        method, path, metrics = compare_registration_methods(
            **kwargs, support_points=support
        )
        assert method == selected
        assert path == get_stage_atomarray_npz(**kwargs, coord_type=selected)
        assert metrics["best_recall"] == 1.0

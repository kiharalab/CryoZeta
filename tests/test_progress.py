# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""CPU and shell tests for opt-in CZ_PROGRESS JSON line reporting."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cryozeta.configs import parse_configs
from cryozeta.configs.configs_base import configs as base_configs
from cryozeta.configs.configs_data import data_configs
from cryozeta.em.utils import sliding_window_inference
from cryozeta.model import cryozeta as cryozeta_mod
from cryozeta.model.cryozeta import CryoZeta
from cryozeta.model.diffusion_sampler import InferenceNoiseScheduler, sample_diffusion
from cryozeta.model.modules.empairformer import EMPairformerStack
from cryozeta.runner import combine, dumper, inference_detection
from cryozeta.utils.progress import (
    PROGRESS_PREFIX,
    VALID_STAGES,
    ProgressTracker,
    emit_progress,
    format_progress_line,
    progress_context,
    progress_enabled,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_KEYS = {
    "stage",
    "label",
    "completed",
    "total",
    "unit",
    "eta_seconds",
    "timestamp",
}


def _parse_progress_lines(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith(f"{PROGRESS_PREFIX} "):
            payload = json.loads(line[len(PROGRESS_PREFIX) + 1 :])
            assert set(payload.keys()) == EXPECTED_KEYS
            assert payload["stage"] in VALID_STAGES
            assert isinstance(payload["label"], str)
            assert isinstance(payload["completed"], int) and payload["completed"] >= 0
            assert payload["total"] is None or (
                isinstance(payload["total"], int) and payload["total"] >= 0
            )
            assert isinstance(payload["unit"], str)
            assert payload["eta_seconds"] is None or (
                isinstance(payload["eta_seconds"], (int, float))
                and not isinstance(payload["eta_seconds"], bool)
                and payload["eta_seconds"] >= 0
            )
            assert (
                isinstance(payload["timestamp"], (int, float))
                and not isinstance(payload["timestamp"], bool)
                and payload["timestamp"] > 0
            )
            events.append(payload)
    return events


def test_progress_opt_in_and_rank_filtering(monkeypatch):
    monkeypatch.delenv("CRYOZETA_PROGRESS", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    buf = io.StringIO()
    assert not progress_enabled()
    assert not emit_progress("trunk", "Test", 0, 10, "blocks", stream=buf)
    assert buf.getvalue() == ""

    monkeypatch.setenv("CRYOZETA_PROGRESS", "0")
    assert not progress_enabled()

    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    assert progress_enabled()
    assert emit_progress("trunk", "Test", 2, 10, "blocks", 4.25, stream=buf)
    events = _parse_progress_lines(buf.getvalue())
    assert events[0].pop("timestamp") > 0
    assert events == [
        {
            "stage": "trunk",
            "label": "Test",
            "completed": 2,
            "total": 10,
            "unit": "blocks",
            "eta_seconds": 4.2,
        }
    ]

    monkeypatch.setenv("RANK", "1")
    assert not progress_enabled()


def test_progress_tracker_eta_and_context(monkeypatch):
    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    monkeypatch.delenv("RANK", raising=False)
    now = [100.0]
    buf = io.StringIO()

    with progress_context("CryoZeta"):
        tracker = ProgressTracker(
            "trunk",
            total=4,
            unit="blocks",
            label="Starting",
            clock=lambda: now[0],
            stream=buf,
        )
        tracker.start(completed=0)
        now[0] = 102.0
        tracker.update(1, label="Block 1/4")
        now[0] = 105.0
        tracker.update(2, label="Block 2/4")
        now[0] = 108.0
        tracker.finish(label="Done")

    events = _parse_progress_lines(buf.getvalue())
    assert [e["completed"] for e in events] == [0, 1, 2, 4]
    assert [e["eta_seconds"] for e in events] == [None, 6.0, 5.0, 0.0]
    assert [e["label"] for e in events] == [
        "CryoZeta: Starting",
        "CryoZeta: Block 1/4",
        "CryoZeta: Block 2/4",
        "CryoZeta: Done",
    ]

    with pytest.raises(ValueError, match="Unsupported progress stage"):
        format_progress_line("unknown", "bad", 0, 1, "items")


def test_detection_sliding_window_and_runner_progress(monkeypatch, tmp_path, capsys):
    class TinyDetector(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, _, d, h, w = x.shape
            return torch.zeros((b, 34, d, h, w), dtype=x.dtype, device=x.device)

    emap = torch.ones((1, 1, 8, 8, 8), dtype=torch.float32)

    monkeypatch.delenv("CRYOZETA_PROGRESS", raising=False)
    out_off = sliding_window_inference(
        input_map=emap,
        output_num_channels=34,
        roi_size=4,
        batch_size=2,
        model=TinyDetector(),
        device=torch.device("cpu"),
        output_device=torch.device("cpu"),
        overlap_ratio=0.5,
        gaussian=False,
    )
    assert _parse_progress_lines(capsys.readouterr().out) == []

    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    out_on = sliding_window_inference(
        input_map=emap,
        output_num_channels=34,
        roi_size=4,
        batch_size=2,
        model=TinyDetector(),
        device=torch.device("cpu"),
        output_device=torch.device("cpu"),
        overlap_ratio=0.5,
        gaussian=False,
    )
    assert torch.equal(out_off, out_on)
    events = _parse_progress_lines(capsys.readouterr().out)
    assert events
    assert all(e["stage"] == "detection" and e["unit"] == "ROIs" for e in events)
    assert events[0]["completed"] == 0
    assert events[-1]["completed"] == events[-1]["total"] == 27
    assert events[-1]["eta_seconds"] == 0.0
    assert [e["completed"] for e in events] == sorted(e["completed"] for e in events)

    # Cached detection short-circuit
    cached_dir = tmp_path / "cached"
    cached_dir.mkdir()
    (cached_dir / "9b0l.pt").write_bytes(b"cached")
    runner = inference_detection.CryoEMInference.__new__(
        inference_detection.CryoEMInference
    )
    runner.config = inference_detection.CryoEMInferenceConfig(
        resolution=3.0, contour_level=0.1, device="cpu"
    )
    runner.device = torch.device("cpu")
    runner.run_inference(tmp_path / "map.mrc", cached_dir, emdb_id="9b0l")
    cached_events = _parse_progress_lines(capsys.readouterr().out)
    assert len(cached_events) == 1
    assert cached_events[0]["stage"] == "detection"
    assert cached_events[0]["completed"] == cached_events[0]["total"] == 1
    assert cached_events[0]["eta_seconds"] == 0.0


def test_trunk_block_level_progress_and_exact_parity(monkeypatch, capsys):
    class TinyBlock(nn.Module):
        def __init__(self, delta: float):
            super().__init__()
            self.delta = delta

        def forward(self, s, z, pz, p, **_kwargs):
            return s + self.delta, z + self.delta, pz + self.delta, p + self.delta

    stack = EMPairformerStack.__new__(EMPairformerStack)
    nn.Module.__init__(stack)
    stack.n_blocks = 3
    stack.n_heads = 1
    stack.blocks_per_ckpt = 1
    stack.blocks = nn.ModuleList([TinyBlock(1.0), TinyBlock(2.0), TinyBlock(4.0)])
    stack.eval()

    model = CryoZeta.__new__(CryoZeta)
    nn.Module.__init__(model)
    model.eval()
    model.configs = SimpleNamespace(
        infer_setting=SimpleNamespace(),
        use_lma=False,
        use_affinity=False,
    )
    model.input_embedder = lambda features, **_: (
        features["s"],
        features["pz"],
        features["p"],
    )
    model.template_embedder = SimpleNamespace(n_blocks=0)
    model.msa_module = lambda features, z, s, **_: z
    model.empairformer_stack = stack
    model.relative_position_encoding = lambda features: torch.zeros_like(features["z"])
    for name in (
        "sinit",
        "zinit1",
        "zinit2",
        "pzinit",
        "pinit",
        "token_bond",
        "z_cycle",
        "s",
        "pz",
        "p",
    ):
        setattr(model, f"linear_no_bias_{name}", nn.Identity())
    for name in ("z_cycle", "s", "pz", "p"):
        setattr(model, f"layernorm_{name}", nn.Identity())

    features = {
        "s": torch.ones(4, 8),
        "z": torch.zeros(4, 4, 8),
        "pz": torch.ones(2, 4, 8),
        "p": torch.ones(2, 2, 8),
        "token_bonds": torch.zeros(4, 4),
        "pair_mask": torch.ones(4, 4),
    }

    monkeypatch.delenv("CRYOZETA_PROGRESS", raising=False)
    with torch.no_grad():
        expected = model.get_empairformer_output(features, N_cycle=2, inplace_safe=True)
    assert _parse_progress_lines(capsys.readouterr().out) == []

    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    with torch.no_grad():
        actual = model.get_empairformer_output(features, N_cycle=2, inplace_safe=True)
    for exp_t, act_t in zip(expected, actual, strict=True):
        assert torch.equal(exp_t, act_t)

    events = _parse_progress_lines(capsys.readouterr().out)
    assert all(e["stage"] == "trunk" and e["unit"] == "blocks" for e in events)
    assert all(e["total"] == 6 for e in events)
    block_events = [e for e in events if "block " in e["label"]]
    assert [e["completed"] for e in block_events] == [1, 2, 3, 4, 5, 6]
    assert block_events[0]["label"] == "Trunk cycle 1/2, block 1/3"
    assert block_events[2]["label"] == "Trunk cycle 1/2, block 3/3"
    assert block_events[3]["label"] == "Trunk cycle 2/2, block 1/3"
    assert block_events[-1]["label"] == "Trunk cycle 2/2, block 3/3"
    assert block_events[-1]["eta_seconds"] == 0.0


def test_diffusion_step_progress(monkeypatch, capsys):
    class DummyDenoise(nn.Module):
        def compute_pair_conditioning(self, z_trunk, **_kwargs):
            return z_trunk

        def forward(self, x_noisy, **_kwargs):
            return x_noisy * 0.5

    schedule = InferenceNoiseScheduler()(N_step=3, device=torch.device("cpu"))
    input_feature_dict = {"atom_to_token_idx": torch.zeros(5, dtype=torch.long)}
    s_inputs = torch.zeros(4, 8)
    s_trunk = torch.zeros(4, 8)
    z_trunk = torch.zeros(4, 4, 8)

    monkeypatch.delenv("CRYOZETA_PROGRESS", raising=False)
    with torch.no_grad():
        sample_diffusion(
            denoise_net=DummyDenoise(),
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            noise_schedule=schedule,
            N_sample=2,
            diffusion_chunk_size=1,
        )
    assert _parse_progress_lines(capsys.readouterr().out) == []

    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    with torch.no_grad():
        out = sample_diffusion(
            denoise_net=DummyDenoise(),
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            noise_schedule=schedule,
            N_sample=2,
            diffusion_chunk_size=1,
        )
    assert out.shape == (2, 5, 3)
    events = _parse_progress_lines(capsys.readouterr().out)
    assert all(e["stage"] == "diffusion" and e["unit"] == "steps" for e in events)
    assert [e["completed"] for e in events] == [0, 1, 2, 3, 4, 5, 6]
    assert all(e["total"] == 6 for e in events)
    assert events[1]["label"] == "Diffusion sample 1/2, step 1/3"
    assert events[-1]["label"] == "Diffusion sample 2/2, step 3/3"
    assert events[-1]["eta_seconds"] == 0.0


@pytest.mark.parametrize(
    ("trigger_vesper", "valid_vesper"),
    [(False, True), (True, True), (True, False)],
    ids=["point-fits", "vesper-fits", "vesper-no-poses"],
)
def test_fitting_progress_including_vesper_fallback(
    monkeypatch, tmp_path, capsys, trigger_vesper, valid_vesper
):
    model = CryoZeta.__new__(CryoZeta)
    nn.Module.__init__(model)
    model.eval()
    model.use_confidence_head = False
    model.configs = SimpleNamespace(
        sample_diffusion={"N_sample": 2, "N_step": 2},
        infer_setting=SimpleNamespace(sample_diffusion_chunk_size=1),
        use_lma=False,
    )
    model.input_embedder = nn.Linear(2, 2)
    model.diffusion_module = SimpleNamespace(
        to=lambda _dev: None,
        compute_pair_conditioning=lambda **_: torch.zeros(2, 2, 2),
    )
    model.point_residue_head = lambda x: torch.zeros(1, 2, 2)
    model.point_noise_head = lambda x: torch.zeros(1, 2, 2)
    model.inference_noise_scheduler = lambda **_: torch.tensor([1.0, 0.5, 0.0])
    model._offload_trunk = lambda: None
    model._reload_trunk = lambda _dev: None
    model.get_empairformer_output = lambda **_: (
        torch.zeros(2, 2),
        torch.zeros(2, 2),
        torch.zeros(2, 2, 2),
        torch.zeros(2, 2, 2),
        torch.zeros(2, 2, 2),
    )
    model.sample_diffusion = lambda **_: torch.zeros(2, 2, 3)

    recall_val = [0.0, 0.0] if trigger_vesper else [0.5, 0.4]
    zeros = [0.0, 0.0]
    coords = torch.zeros(2, 2, 3)

    monkeypatch.setattr(cryozeta_mod, "MapScorer", lambda *a, **kw: None)
    monkeypatch.setattr(
        cryozeta_mod,
        "FitModelPoints",
        lambda *a, **kw: (coords, recall_val, zeros, zeros),
    )
    monkeypatch.setattr(
        cryozeta_mod,
        "FitModelPointsTeaser",
        lambda *a, **kw: (coords, recall_val, zeros, zeros),
    )
    contours = []

    def fit_vesper(**kwargs):
        contours.append((kwargs["contour_level"], kwargs["contour_level_map"]))
        recall = [0.8, 0.7] if valid_vesper else [float("nan")] * 2
        return coords, recall, zeros, zeros

    warnings = []
    monkeypatch.setattr(
        cryozeta_mod.logger,
        "warning",
        lambda message, *args: warnings.append(message.format(*args)),
    )
    monkeypatch.setattr(cryozeta_mod, "FitModelVESPER", fit_vesper)
    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")

    atom_array = SimpleNamespace(
        centre_atom_mask=np.array([True, True]),
        element=np.array(["C", "C"]),
    )
    features = {
        "residue_index": torch.arange(2),
        "atom_array": atom_array,
        "entity_poly_type": {},
        "pdb_id": "test_target",
        "contour_level": 0.105,
        "sequences": [],
        "em_support_points": torch.zeros(2, 3),
        "all_support_points": torch.zeros(2, 3),
        "dump_dir": str(tmp_path),
    }

    with torch.no_grad():
        result, _, _ = model.main_inference_loop(features, N_cycle=1, inplace_safe=True)

    if valid_vesper:
        assert "coordinate_superimposed" in result
    else:
        torch.testing.assert_close(result["coordinate"], coords)
        assert "coordinate_superimposed" not in result
        assert "superimposed_fits" not in result
        assert warnings == [
            "test_target: VESPER produced no registered pose. Keeping raw predictions."
        ]
        assert (tmp_path / "saved_data" / "scores.csv").read_text().splitlines() == [
            "pdb_id,sample_idx,method,recall,ccc_mask,ccc_box,num_dist_over_4,recall_ccmask_ca"
        ]

    assert contours == ([(0.105, 0.105)] if trigger_vesper else [])
    events = _parse_progress_lines(capsys.readouterr().out)
    fit_events = [e for e in events if e["stage"] == "fitting"]
    expected_total = 4 if trigger_vesper else 3
    assert fit_events[0]["completed"] == 0
    assert fit_events[-1]["completed"] == expected_total
    assert fit_events[-1]["total"] == expected_total
    assert fit_events[-1]["eta_seconds"] == 0.0
    if trigger_vesper:
        assert any("VESPER" in e["label"] for e in fit_events)
    else:
        assert not any("VESPER" in e["label"] for e in fit_events)


def test_export_dumper_and_combine_progress(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CRYOZETA_PROGRESS", "1")
    monkeypatch.setattr(dumper, "save_structure_cif", lambda **_: None)

    writer = dumper.DataDumper(str(tmp_path / "out"), stage_name="CryoZeta")
    pred = {
        "coordinate": torch.zeros(2, 1, 3),
        "coordinate_superimposed": torch.zeros(2, 1, 3),
    }
    writer.dump("targetA", 101, pred, atom_array=object(), entity_poly_type={})
    dump_events = _parse_progress_lines(capsys.readouterr().out)
    assert all(
        e["stage"] == "export" and e["unit"] == "structures" for e in dump_events
    )
    assert [e["completed"] for e in dump_events] == [0, 1, 2, 3, 4, 4]
    assert dump_events[-1]["total"] == 4
    assert dump_events[-1]["eta_seconds"] == 0.0

    # Combine step
    dump_root = tmp_path / "combine_root"
    scores_dir = dump_root / "targetA" / "CryoZeta" / "saved_data"
    scores_dir.mkdir(parents=True)
    (scores_dir / "scores.csv").write_text(
        "pdb_id,sample_idx,method,recall,ccc_mask,ccc_box,num_dist_over_4,recall_ccmask_ca\n"
        "targetA,0,teaser,0.9,0.8,0.7,0,1.7\n",
        encoding="utf-8",
    )
    cif_dir = dump_root / "targetA" / "CryoZeta" / "seed_101" / "predictions_teaser"
    cif_dir.mkdir(parents=True)
    (cif_dir / "targetA_sample_0.cif").write_text("data_test\n", encoding="utf-8")
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps([{"name": "targetA"}]), encoding="utf-8")

    combine.main(
        dump_dir=str(dump_root),
        input_json_path=str(input_json),
        num_select=1,
        seeds="101",
    )
    combine_events = _parse_progress_lines(capsys.readouterr().out)
    assert all(
        e["stage"] == "export" and e["unit"] == "entries" for e in combine_events
    )
    assert combine_events[0]["completed"] == 0
    assert combine_events[-1]["completed"] == combine_events[-1]["total"] == 1
    assert combine_events[-1]["eta_seconds"] == 0.0


def test_checkpoint_state_dict_compatibility_unchanged():
    cfg = parse_configs(
        {**base_configs, "data": data_configs},
        arg_str=" ",
        fill_required_with_null=True,
    )
    with torch.device("meta"):
        model = CryoZeta(cfg)
    keys = set(model.state_dict().keys())
    assert any(k.startswith("empairformer_stack.blocks.0.") for k in keys)
    assert not any("progress" in k for k in keys)


def _run_inference_demo_stubbed(
    tmp_path: Path,
    extra_args: list[str],
    env_overrides: dict[str, str] | None = None,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    invocations = tmp_path / "invocations.log"

    def _stub(name: str, body: str) -> None:
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(0o755)

    _stub("uname", "echo x86_64\n")
    _stub(
        "nvidia-smi",
        'case "$*" in *compute_cap*) echo 8.6 ;; *--query-gpu*) echo GPU ;; '
        '*) echo "| Driver Version: 580.95  CUDA Version: 13.2 |" ;; esac\n',
    )
    _stub(
        "pixi",
        f"""
while [ $# -gt 0 ]; do
    case "$1" in
        run|--no-install|--frozen) shift ;;
        --manifest-path|-e) shift 2 ;;
        *) break ;;
    esac
done
if [ "$1" = "bash" ] && [ "$2" = "-c" ]; then
    echo "{tmp_path}/conda"
    exit 0
fi
printf '%s|CRYOZETA_PROGRESS=%s\\n' "$1" "${{CRYOZETA_PROGRESS:-}}" >> "{invocations}"
exit 0
""",
    )

    assets = tmp_path / "assets"
    assets.mkdir(exist_ok=True)
    for fname in (
        "cryozeta-v0.0.1.safetensors",
        "cryozeta-interpolate-v0.0.1.safetensors",
        "cryozeta-detection-v0.0.1.safetensors",
    ):
        (assets / fname).write_bytes(b"stub")
    input_json = tmp_path / "input.json"
    input_json.write_text("[]", encoding="utf-8")
    out_dir = tmp_path / "output"

    run_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "PIXI_ENV",
            "PIXI_ENVIRONMENT_NAME",
            "CRYOZETA_CUDA",
            "CRYOZETA_PROGRESS",
            "CUDA_VISIBLE_DEVICES",
        )
    }
    run_env["PATH"] = f"{bin_dir}:{run_env['PATH']}"
    run_env["CRYOZETA_ASSETS_DIR"] = str(assets)
    run_env.update(env_overrides or {})

    result = subprocess.run(
        [
            "bash",
            str(ROOT / "inference_demo.sh"),
            "-e",
            "default",
            "-g",
            "0",
            "-i",
            str(input_json),
            "-o",
            str(out_dir),
            *extra_args,
        ],
        cwd=ROOT,
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    calls = (
        invocations.read_text(encoding="utf-8").splitlines()
        if invocations.exists()
        else []
    )
    return result.stdout, calls


def test_inference_demo_shell_progress_opt_in_and_modes(tmp_path):
    # Opt-in disabled by default
    stdout_off, calls_off = _run_inference_demo_stubbed(tmp_path / "off", [])
    assert _parse_progress_lines(stdout_off) == []
    assert calls_off == [
        "cryozeta-detection|CRYOZETA_PROGRESS=",
        "cryozeta-inference|CRYOZETA_PROGRESS=",
        "cryozeta-inference|CRYOZETA_PROGRESS=",
        "cryozeta-combine|CRYOZETA_PROGRESS=",
    ]

    # Enabled: combined mode
    stdout_on, calls_on = _run_inference_demo_stubbed(
        tmp_path / "combined", [], {"CRYOZETA_PROGRESS": "1"}
    )
    events = _parse_progress_lines(stdout_on)
    assert [e["stage"] for e in events] == ["detection", "trunk", "trunk", "export"]
    assert calls_on == [
        "cryozeta-detection|CRYOZETA_PROGRESS=1",
        "cryozeta-inference|CRYOZETA_PROGRESS=1",
        "cryozeta-inference|CRYOZETA_PROGRESS=1",
        "cryozeta-combine|CRYOZETA_PROGRESS=1",
    ]

    # Enabled: single-model cryozeta without combine
    stdout_single, calls_single = _run_inference_demo_stubbed(
        tmp_path / "single",
        ["--mode", "cryozeta", "--skip-combine"],
        {"CRYOZETA_PROGRESS": "1"},
    )
    single_events = _parse_progress_lines(stdout_single)
    assert [e["stage"] for e in single_events] == ["detection", "trunk"]
    assert len(calls_single) == 2

    # Enabled: skipped detection + skipped inference + combine
    stdout_skip, calls_skip = _run_inference_demo_stubbed(
        tmp_path / "skip",
        ["--mode", "cryozeta", "--skip-detection", "--skip-inference", "--combine"],
        {"CRYOZETA_PROGRESS": "1"},
    )
    skip_events = _parse_progress_lines(stdout_skip)
    assert [e["stage"] for e in skip_events] == [
        "detection",
        "trunk",
        "diffusion",
        "fitting",
        "export",
    ]
    assert all(e["eta_seconds"] == 0.0 for e in skip_events[:4])
    assert calls_skip == ["cryozeta-combine|CRYOZETA_PROGRESS=1"]

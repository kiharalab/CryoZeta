from __future__ import annotations

import base64
import gzip
import http.client
import io
import json
import socket
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import quote

import numpy as np
import pytest
import torch
from biotite.structure.io import pdbx

from cryozeta.configs.configs_inference import inference_configs
from cryozeta.data.support_points_io import (
    format_support_points_cif,
    write_support_points_cif,
)
from cryozeta.em.utils import write_coords_to_pdb
from cryozeta.runner import combine, inference as inference_runner, inference_detection
from cryozeta.runner.prepare_jobs import Job, JobRuntimeStatus
from cryozeta.runner.prepare_json_ui import _Handler, _Server
from cryozeta.runner.prepare_results import parse_pdb_coords


class FakeJobs:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.launched: dict[str, tuple[Job, list[str]]] = {}

    def launch(self, name: str, args: list[str], log: Path) -> Job:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch()
        exit_file = self.root / f"{name}.exit"
        exit_file.write_text("0\n", encoding="utf-8")
        job = Job(workspace=f"ws-{name}", log=log, exit_file=exit_file)
        self.launched[name] = (job, list(args))
        return job

    def status(self, job: Job) -> JobRuntimeStatus:
        return JobRuntimeStatus("completed", 0)

    def running(self, job: Job) -> bool:
        return False

    def terminate(self, job: Job) -> None:
        pass

    def close(self) -> None:
        pass


def _start_server(
    store_path: Path,
    *,
    workspace_dir: Path | None = None,
    jobs=None,
    password: str | None = None,
    read_only: bool = False,
):
    server = _Server(
        0,
        workspace_dir=workspace_dir or (store_path.parent / "workspace"),
        store_path=store_path,
        jobs=jobs,
        discover_herdr=False,
        password=password,
        read_only=read_only,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server: _Server, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _auth_header(password: str) -> str:
    return "Basic " + base64.b64encode(f"cryozeta:{password}".encode()).decode("ascii")


def _request_raw(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | dict | None = None,
    headers: dict[str, str] | None = None,
    password: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        req_headers = {"Host": f"127.0.0.1:{port}"}
        if password is not None:
            req_headers["Authorization"] = _auth_header(password)
        if headers:
            req_headers.update(headers)
        payload: bytes | None = None
        if isinstance(body, dict):
            payload = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
            req_headers.setdefault("Content-Length", str(len(payload)))
        elif isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
            if "Transfer-Encoding" not in req_headers:
                req_headers.setdefault("Content-Length", str(len(payload)))
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _request_json(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | dict | None = None,
    headers: dict[str, str] | None = None,
    password: str | None = None,
) -> tuple[int, dict]:
    status, _, raw = _request_raw(
        port, method, path, body=body, headers=headers, password=password
    )
    return status, json.loads(raw.decode("utf-8"))


def _minimal_cif(entry_id: str, x: float, y: float, z: float) -> str:
    return format_support_points_cif([([(x, y, z)], "CA", "A")], entry_id=entry_id)


def _write_job_outputs(output_dir: Path, name: str) -> None:
    entry_dir = output_dir / name
    # Final combined CIFs (including numeric order test: 0, 2, 10)
    final_dir = entry_dir / "CryoZeta-Final"
    final_dir.mkdir(parents=True, exist_ok=True)
    for idx in (10, 0, 2):
        (final_dir / f"{name}_sample_{idx}.cif").write_text(
            _minimal_cif(f"final_{idx}", float(idx), 1.0, 2.0), encoding="utf-8"
        )

    # CryoZeta stage: superimposed, svd_0.8, teaser, and raw unfitted predictions
    seed_dir = entry_dir / "CryoZeta" / "seed_101"
    for pred_dir, offset in (
        ("predictions_superimposed", 10.0),
        ("predictions_svd_0.8", 20.0),
        ("predictions_teaser", 30.0),
        ("predictions", 99.0),
    ):
        d = seed_dir / pred_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}_sample_0.cif").write_text(
            _minimal_cif(pred_dir, offset, offset + 1, offset + 2), encoding="utf-8"
        )

    # Selected support points CIF (exported by opt-in UI inference)
    sp_dir = seed_dir / "support_points"
    write_support_points_cif(
        sp_dir / f"{name}_selected_support_points.cif",
        [([(11.5, 22.5, 33.5), (44.5, 55.5, 66.5)], "CA", "A")],
        entry_id=f"{name}_selected",
    )

    # Detection outputs: both opt-in CIF and legacy PDBs + a hostile .pt file
    det_dir = entry_dir / "CryoZeta-Detection"
    det_dir.mkdir(parents=True, exist_ok=True)
    write_support_points_cif(
        det_dir / f"{name}_detected_support_points.cif",
        [([(1.25, 2.5, 3.75)], "CA", "A"), ([(4.25, 5.5, 6.75)], "C1'", "B")],
        entry_id=f"{name}_detected",
    )
    (det_dir / f"{name}.pt").write_bytes(b"NOT_A_SAFE_PICKLE_NEVER_LOAD")
    saved_dir = entry_dir / "CryoZeta" / "saved_data"
    saved_dir.mkdir(parents=True, exist_ok=True)
    (saved_dir / f"output_dict_{name}.pt").write_bytes(b"NOT_A_SAFE_PICKLE_NEVER_LOAD")


def test_support_points_cif_parses_in_biotite_and_pdb_overflow(tmp_path):
    cif_path = write_support_points_cif(
        tmp_path / "points.cif",
        [
            (np.array([[10.125, 20.25, 30.5], [1.0, 2.0, 3.0]]), "CA", "A"),
            (torch.tensor([[40.0, 50.0, 60.0]]), "C1'", "B"),
        ],
        entry_id="test_pts",
    )
    assert cif_path is not None
    cif = pdbx.CIFFile.read(str(cif_path))
    atoms = pdbx.get_structure(cif, model=1)
    assert len(atoms) == 3
    assert all(atoms.hetero)
    np.testing.assert_allclose(
        atoms.coord,
        [[10.125, 20.25, 30.5], [1.0, 2.0, 3.0], [40.0, 50.0, 60.0]],
        atol=1e-3,
    )
    assert list(atoms.atom_name) == ["CA", "CA", "C1'"]
    assert list(atoms.chain_id) == ["A", "A", "B"]

    # Legacy PDB parser handles standard lines AND >9999 residue overflow lines.
    pdb_path = tmp_path / "legacy_CA.pdb"
    write_coords_to_pdb(np.array([[1.234, 2.345, 3.456]]), pdb_path, atom_type="CA")
    with pdb_path.open("a", encoding="utf-8") as f:
        f.write(
            "ATOM  10001  CA  ALA A10001      12.500  23.750 -34.125  1.00  0.00           C\n"
        )
    coords = parse_pdb_coords(pdb_path)
    assert coords == [(1.234, 2.345, 3.456), (12.5, 23.75, -34.125)]


def test_opt_in_support_point_export_preserves_defaults(tmp_path, monkeypatch):
    # Default inference config keeps export disabled so CLI/benchmark semantics stay unchanged.
    assert inference_configs["export_support_points"] is False

    # UI launch opts in via --export-support-points.
    jobs = Mock()
    handler = SimpleNamespace(
        server=SimpleNamespace(jobs=jobs, sessions={}, workspace_dir=tmp_path),
        _respond=Mock(),
    )
    config = {
        "gpu": "0",
    }
    _Handler._launch(handler, {"entries": [{"name": "entry1"}], "config": config})
    _, args, _ = jobs.launch.call_args.args
    assert "--export-support-points" in args
    assert "--save-map-predictions" in args
    # Native detection default keeps predicted map saving disabled.
    assert inference_detection.CryoEMInferenceConfig().save_map_predictions is False

    # Inference helper exports exact selected & detected tensors as non-pickle mmCIF.
    stage_dir = tmp_path / "out" / "entry1" / "CryoZeta"
    selected = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detected = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    inference_runner._export_support_points_artifacts(
        entry_stage_dir=str(stage_dir),
        seed=101,
        sample_name="entry1",
        input_feature_dict={
            "em_support_points": selected,
            "all_support_points": detected,
        },
    )
    sel_cif = (
        stage_dir / "seed_101" / "support_points" / "entry1_selected_support_points.cif"
    )
    det_cif = (
        stage_dir / "seed_101" / "support_points" / "entry1_detected_support_points.cif"
    )
    assert sel_cif.is_file()
    assert det_cif.is_file()
    sel_atoms = pdbx.get_structure(pdbx.CIFFile.read(str(sel_cif)), model=1)
    det_atoms = pdbx.get_structure(pdbx.CIFFile.read(str(det_cif)), model=1)
    np.testing.assert_allclose(sel_atoms.coord, selected.numpy(), atol=1e-3)
    np.testing.assert_allclose(det_atoms.coord, detected.numpy(), atol=1e-3)

    # Detection post_process writes detected CIF ONLY when export_support_points=True.
    monkeypatch.setattr(
        inference_detection,
        "get_shifted_indices",
        lambda point_cd, **kwargs: point_cd,
    )
    monkeypatch.setattr(
        inference_detection,
        "_meanshiftpp_gpu_fallback",
        lambda points, **kwargs: torch.zeros_like(points),
    )
    prot_ca = torch.zeros((4, 4, 4), dtype=torch.float32)
    prot_ca[1, 2, 3] = 0.9
    rdna_c1p = torch.zeros((4, 4, 4), dtype=torch.float32)
    rdna_c1p[2, 1, 0] = 0.9
    maps_dict = {
        "prot_ca_map": prot_ca,
        "rdna_c1p_map": rdna_c1p,
        "prot_bb_map": torch.zeros_like(prot_ca),
        "rdna_sugar_map": torch.zeros_like(prot_ca),
        "residue_features": torch.zeros((24, 4, 4, 4), dtype=torch.float32),
    }
    voxel_size = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    origin = np.array([10.0, 20.0, 30.0], dtype=np.float32)

    det_off = tmp_path / "det_off"
    det_off.mkdir()
    inference_detection.post_process(
        maps_dict,
        voxel_size,
        origin,
        det_off,
        "emd1",
        resolution=3.0,
        disable_interpolation=True,
        config=inference_detection.CryoEMInferenceConfig(export_support_points=False),
    )
    assert not (det_off / "emd1_detected_support_points.cif").exists()

    det_on = tmp_path / "det_on"
    det_on.mkdir()
    inference_detection.post_process(
        maps_dict,
        voxel_size,
        origin,
        det_on,
        "emd1",
        resolution=3.0,
        disable_interpolation=True,
        config=inference_detection.CryoEMInferenceConfig(export_support_points=True),
    )
    det_out = det_on / "emd1_detected_support_points.cif"
    assert det_out.is_file()
    atoms = pdbx.get_structure(pdbx.CIFFile.read(str(det_out)), model=1)
    # index [1, 2, 3] reversed -> [3, 2, 1] * 2 + [10, 20, 30] = [16, 24, 32]
    # index [2, 1, 0] reversed -> [0, 1, 2] * 2 + [10, 20, 30] = [10, 22, 34]
    np.testing.assert_allclose(
        atoms.coord, [[16.0, 24.0, 32.0], [10.0, 22.0, 34.0]], atol=1e-3
    )


def test_results_api_manifest_gzip_density_support_points_and_security(
    tmp_path, monkeypatch
):
    # Ensure no unsafe pickle loader is ever invoked by visualization endpoints.
    def fail_torch_load(*args, **kwargs):
        raise AssertionError("torch.load must never be called for visualization")

    monkeypatch.setattr(torch, "load", fail_torch_load)

    store_path = tmp_path / "state" / "jobs.db"
    raw_mrc_bytes = b"MAP \x00\x01\x02\x03" * 2048
    gz_map = tmp_path / "inputs" / "emd_1234.mrc.gz"
    gz_map.parent.mkdir(parents=True)
    gz_map.write_bytes(gzip.compress(raw_mrc_bytes))

    other_map = tmp_path / "inputs" / "other.mrc"
    other_map.write_bytes(b"OTHER_MAP_DATA")

    workspace_dir = tmp_path / "workspace"
    fake_jobs = FakeJobs(tmp_path / "herdr")
    server, thread = _start_server(
        store_path, workspace_dir=workspace_dir, jobs=fake_jobs, password="secret"
    )
    port = server.server_port

    try:
        # Unauthenticated requests are rejected by LAN Basic Auth.
        st, _, _ = _request_raw(port, "GET", "/api/results?session=unknown")
        assert st == 401

        # Launch a job with entry1 (explicitly recorded gzip map) and entry2 (no map).
        st, launch = _request_json(
            port,
            "POST",
            "/api/launch",
            body={
                "entries": [
                    {
                        "name": "entry1",
                        "map_path": str(gz_map),
                        "contour_level": 0.045,
                    },
                    {"name": "entry2"},
                ],
                "config": {
                    "gpu": "0",
                },
                "input_name": "job.json",
            },
            password="secret",
        )
        assert st == 200
        session = launch["session"]
        out_dir = (workspace_dir / "outputs" / session).resolve()
        json_path = out_dir / "job.json"
        assert json_path.is_file()

        # Tamper with input JSON on disk after launch -> must NOT affect recorded map!
        json_path.write_text(
            json.dumps([{"name": "entry1", "map_path": str(other_map)}]),
            encoding="utf-8",
        )

        # Populate generated outputs for entry1 and legacy PDB-only outputs for entry2.
        _write_job_outputs(out_dir, "entry1")
        # Also place an unrecorded .mrc inside entry2's output dir -> MUST NOT be offered!
        (out_dir / "entry2" / "CryoZeta-Detection").mkdir(parents=True)
        (out_dir / "entry2" / "sneaky.mrc").write_bytes(b"SNEAKY")
        write_coords_to_pdb(
            np.array([[5.0, 6.0, 7.0]]),
            out_dir / "entry2" / "CryoZeta-Detection" / "entry2_CA.pdb",
            atom_type="CA",
        )

        # Place an outside-root symlink inside entry1's Final dir -> MUST be ignored!
        secret_file = tmp_path / "outside_secret.cif"
        secret_file.write_text("SECRET_CONTENT", encoding="utf-8")
        (out_dir / "entry1" / "CryoZeta-Final" / "entry1_sample_99.cif").symlink_to(
            secret_file
        )

        # Unknown artifact ID BEFORE manifest issuance -> 404.
        st, _ = _request_json(
            port,
            "GET",
            f"/api/results/file/s_{'0' * 24}.cif?session={session}",
            password="secret",
        )
        assert st == 404

        # Fetch results manifest.
        st, results = _request_json(
            port, "GET", f"/api/results?session={session}", password="secret"
        )
        assert st == 200
        assert len(results["entries"]) == 2
        e1, e2 = results["entries"]

        assert e1["name"] == "entry1"
        assert e1["contour_level"] == pytest.approx(0.045)

        # Fitted structures come first (Final #1, #3, #11 in numeric order), raw last and clearly marked.
        labels = [s["label"] for s in e1["structures"]]
        assert labels[:3] == ["Final #1", "Final #3", "Final #11"]
        assert "Final #100" not in labels  # symlink outside output_dir excluded!
        assert labels[3] == "CryoZeta / Superimposed #1"
        assert labels[4] == "CryoZeta / SVD 0.8 #1"
        assert labels[5] == "CryoZeta / TEASER++ #1"
        assert labels[-1] == "CryoZeta / Raw (unfitted) #1"

        # Density metadata and gzip serving (URL never ends with .gz!).
        density = e1["density"]
        assert density is not None
        assert density["label"] == "emd_1234.mrc.gz"
        assert density["format"] == "ccp4"
        assert density["is_binary"] is True
        assert not density["url"].split("?")[0].endswith(".gz")

        # Fetch gzipped density WITH Accept-Encoding: gzip -> Content-Encoding: gzip, decodes cleanly!
        st, hdrs, body = _request_raw(
            port,
            "GET",
            density["url"],
            headers={"Accept-Encoding": "gzip, deflate"},
            password="secret",
        )
        assert st == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert "accept-encoding" in hdrs.get("vary", "").lower()
        assert not hdrs.get("content-disposition", "").endswith('.gz"')
        assert gzip.decompress(body) == raw_mrc_bytes

        # Fetch gzipped density WITHOUT Accept-Encoding: gzip -> decompressed raw MRC bytes!
        st, hdrs, body = _request_raw(
            port,
            "GET",
            density["url"],
            headers={"Accept-Encoding": "identity"},
            password="secret",
        )
        assert st == 200
        assert "content-encoding" not in hdrs
        assert body == raw_mrc_bytes

        # Support points: both selected and detected exposed as valid mmCIF.
        sp_labels = [p["label"] for p in e1["support_points"]]
        assert sp_labels == ["Selected support points", "Detected support points"]
        st, hdrs, sel_bytes = _request_raw(
            port, "GET", e1["support_points"][0]["url"], password="secret"
        )
        assert st == 200
        assert "chemical/x-mmcif" in hdrs["content-type"]
        sel_atoms = pdbx.get_structure(
            pdbx.CIFFile.read(io.StringIO(sel_bytes.decode("utf-8"))), model=1
        )
        np.testing.assert_allclose(
            sel_atoms.coord, [[11.5, 22.5, 33.5], [44.5, 55.5, 66.5]], atol=1e-3
        )

        # Entry 2: no recorded map -> density is None; legacy _CA.pdb converted safely to mmCIF!
        assert e2["name"] == "entry2"
        assert e2["contour_level"] is None
        assert e2["density"] is None
        assert [p["label"] for p in e2["support_points"]] == ["Detected support points"]
        st, _, e2_sp_bytes = _request_raw(
            port, "GET", e2["support_points"][0]["url"], password="secret"
        )
        assert st == 200
        e2_atoms = pdbx.get_structure(
            pdbx.CIFFile.read(io.StringIO(e2_sp_bytes.decode("utf-8"))), model=1
        )
        np.testing.assert_allclose(e2_atoms.coord, [[5.0, 6.0, 7.0]], atol=1e-3)

        # Security: traversal paths, arbitrary file paths, and cross-session IDs are rejected.
        st, _ = _request_json(
            port,
            "GET",
            f"/api/results/file/../../outside_secret.cif?session={session}",
            password="secret",
        )
        assert st == 404

        # Launch second job and verify session isolation (cannot fetch session 1's ID under session 2).
        st, launch2 = _request_json(
            port,
            "POST",
            "/api/launch",
            body={
                "entries": [{"name": "other"}],
                "config": {
                    "gpu": "0",
                },
            },
            password="secret",
        )
        assert st == 200
        session2 = launch2["session"]
        cross_url = e1["structures"][0]["url"].replace(session, session2)
        st, _ = _request_json(port, "GET", cross_url, password="secret")
        assert st == 404

        # Post-manifest symlink swap outside output_dir is STILL rejected on fetch!
        final0 = out_dir / "entry1" / "CryoZeta-Final" / "entry1_sample_0.cif"
        final0.unlink()
        final0.symlink_to(secret_file)
        st, _ = _request_json(
            port, "GET", e1["structures"][0]["url"], password="secret"
        )
        assert st == 404

        # Valid structure URL survives server restart (persisted manifest).
        valid_struct_url = e1["structures"][1]["url"]
    finally:
        _stop_server(server, thread)

    # Restart server in read_only LAN preview mode -> existing results & streaming STILL work!
    server2, thread2 = _start_server(store_path, jobs=None, read_only=True)
    port2 = server2.server_port
    try:
        st, _, struct_bytes = _request_raw(port2, "GET", valid_struct_url)
        assert st == 200
        assert b"data_final_2" in struct_bytes

        st, res2 = _request_json(port2, "GET", f"/api/results?session={session}")
        assert st == 200
        assert res2["entries"][0]["density"] is not None
    finally:
        _stop_server(server2, thread2)


def test_legacy_job_db_backward_compatibility(tmp_path):
    store_path = tmp_path / "legacy_jobs.db"
    out_dir = tmp_path / "legacy_out"
    log_path = out_dir / "cryozeta-legacy.log"
    (out_dir / "legacy_entry" / "CryoZeta-Final").mkdir(parents=True)
    (out_dir / "legacy_entry" / "CryoZeta-Detection").mkdir(parents=True)
    (
        out_dir / "legacy_entry" / "CryoZeta-Final" / "legacy_entry_sample_0.cif"
    ).write_text(_minimal_cif("legacy_0", 1.0, 2.0, 3.0), encoding="utf-8")
    write_coords_to_pdb(
        np.array([[9.0, 8.0, 7.0]]),
        out_dir / "legacy_entry" / "CryoZeta-Detection" / "legacy_entry_CA.pdb",
        atom_type="CA",
    )
    # Unrecorded map file sitting in output_dir must NEVER be exposed for legacy jobs.
    (out_dir / "legacy_entry" / "unrecorded.mrc").write_bytes(b"NOPE")
    log_path.write_text("done\n", encoding="utf-8")

    # Create DB using the exact pre-change schema (no input_entries_json / result_manifest_json).
    conn = sqlite3.connect(str(store_path))
    conn.execute(
        """
        CREATE TABLE jobs (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            session TEXT NOT NULL UNIQUE,
            state TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_ts REAL NOT NULL,
            finished_at TEXT,
            output_dir TEXT NOT NULL,
            log_path TEXT NOT NULL,
            exit_file TEXT,
            workspace TEXT,
            runner_id TEXT,
            exit_code INTEGER,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            stage TEXT,
            progress_json TEXT,
            progress_offset INTEGER NOT NULL DEFAULT 0,
            progress_tracker_json TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO jobs (
            session, state, created_at, created_ts, finished_at,
            output_dir, log_path, exit_file, workspace, runner_id,
            exit_code, stop_requested, stage, progress_json,
            progress_offset, progress_tracker_json
        )
        VALUES (?, 'completed', '2026-12-01T00:00:00.000000Z', 1700000000.0,
                '2026-12-01T00:01:00.000000Z', ?, ?, NULL, NULL, 'old',
                0, 0, 'export', NULL, 0, NULL)
        """,
        ("cryozeta-legacy", str(out_dir), str(log_path)),
    )
    conn.commit()
    conn.close()

    server, thread = _start_server(store_path, jobs=None)
    port = server.server_port
    try:
        st, jobs_body = _request_json(port, "GET", "/api/jobs")
        assert st == 200
        assert len(jobs_body["jobs"]) == 1
        assert set(jobs_body["jobs"][0]) == {
            "session",
            "state",
            "created_at",
            "finished_at",
            "output_dir",
            "stage",
            "progress",
        }

        st, results = _request_json(port, "GET", "/api/results?session=cryozeta-legacy")
        assert st == 200
        assert len(results["entries"]) == 1
        entry = results["entries"][0]
        assert entry["name"] == "legacy_entry"
        assert entry["contour_level"] is None
        assert entry["density"] is None
        assert [s["label"] for s in entry["structures"]] == ["Final #1"]
        assert [p["label"] for p in entry["support_points"]] == [
            "Detected support points"
        ]
    finally:
        _stop_server(server, thread)


def test_map_upload_gzip_bounded_size_partial_cleanup_and_gates(tmp_path, monkeypatch):
    monkeypatch.setenv("CRYOZETA_MAX_MAP_UPLOAD_BYTES", "2048")
    store_path = tmp_path / "state" / "jobs.db"
    server, thread = _start_server(store_path, jobs=None, password="pw")
    port = server.server_port
    uploads_dir = server.workspace_dir / "uploads"

    try:
        raw_mrc = b"MRC_DATA_" * 64
        gz_payload = gzip.compress(raw_mrc)

        # Unauthenticated -> 401.
        st, _, _ = _request_raw(
            port,
            "POST",
            "/api/uploads/map",
            body=gz_payload,
            headers={"X-CryoZeta-Filename": quote("my map.mrc.gz")},
        )
        assert st == 401

        # Cross-origin -> 403.
        st, body = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=gz_payload,
            headers={
                "X-CryoZeta-Filename": quote("my map.mrc.gz"),
                "Origin": "http://evil.example",
            },
            password="pw",
        )
        assert st == 403

        # Valid gzip upload: stored verbatim WITHOUT unpacking, ending in .mrc.gz.
        st, body = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=gz_payload,
            headers={"X-CryoZeta-Filename": quote("my map 01.mrc.gz")},
            password="pw",
        )
        assert st == 200
        uploaded_path = Path(body["map_path"])
        assert uploaded_path.is_file()
        assert uploaded_path.resolve().is_relative_to(uploads_dir.resolve())
        assert uploaded_path.name.endswith(".mrc.gz")
        assert uploaded_path.read_bytes() == gz_payload  # not unpacked!

        # Chunked transfer-encoding upload (e.g., streaming CompressionStream).
        chunk_body = (
            f"{len(gz_payload):x}\r\n".encode("ascii") + gz_payload + b"\r\n0\r\n\r\n"
        )
        st, body = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=chunk_body,
            headers={
                "X-CryoZeta-Filename": quote("streamed.ccp4.gz"),
                "Transfer-Encoding": "chunked",
            },
            password="pw",
        )
        assert st == 200
        chunked_path = Path(body["map_path"])
        assert chunked_path.read_bytes() == gz_payload
        assert chunked_path.name.endswith(".ccp4.gz")

        # Reject unsupported extensions and traversal filenames.
        for bad_name in (
            "notes.txt",
            "model.pdb",
            "archive.gz",
            ".mrc",
            "../../evil.mrc",
            quote("../evil.mrc"),
            "/tmp/evil.mrc",
        ):
            st, _ = _request_json(
                port,
                "POST",
                "/api/uploads/map",
                body=b"1234",
                headers={"X-CryoZeta-Filename": bad_name},
                password="pw",
            )
            assert st == 400, f"Expected 400 for {bad_name!r}, got {st}"

        # Empty upload -> 400.
        st, _ = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=b"",
            headers={"X-CryoZeta-Filename": "empty.mrc"},
            password="pw",
        )
        assert st == 400

        # Exceeding bounded size -> 413, no .part left behind.
        st, _ = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=b"A" * 3000,
            headers={"X-CryoZeta-Filename": "too_big.mrc"},
            password="pw",
        )
        assert st == 413
        assert not list(uploads_dir.glob("*.part"))

        monkeypatch.setenv("CRYOZETA_UI_UPLOAD_QUOTA_BYTES", str(len(gz_payload)))
        st, _ = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=b"more",
            headers={"X-CryoZeta-Filename": "over-quota.mrc"},
            password="pw",
        )
        assert st == 413
        monkeypatch.delenv("CRYOZETA_UI_UPLOAD_QUOTA_BYTES")

        # Aborted / truncated raw socket upload cleans up partial .part file.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            req = (
                f"POST /api/uploads/map HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: {_auth_header('pw')}\r\n"
                f"X-CryoZeta-Filename: truncated.map\r\n"
                f"Content-Length: 1000\r\n"
                f"\r\n"
            ).encode("ascii") + b"partial-bytes"
            sock.sendall(req)
            sock.shutdown(socket.SHUT_WR)
            sock.recv(4096)
        assert not list(uploads_dir.glob("*.part"))
        assert not list(uploads_dir.glob("*truncated*"))
    finally:
        _stop_server(server, thread)

    # Read-only LAN preview blocks uploads with 403.
    ro_server, ro_thread = _start_server(store_path, jobs=None, read_only=True)
    try:
        st, _ = _request_json(
            ro_server.server_port,
            "POST",
            "/api/uploads/map",
            body=b"1234",
            headers={"X-CryoZeta-Filename": "ro.mrc"},
        )
        assert st == 403
    finally:
        _stop_server(ro_server, ro_thread)


def test_server_map_picker_resolve_and_read_only_preview(tmp_path, monkeypatch):
    assets_root = tmp_path / "assets"
    (assets_root / "examples").mkdir(parents=True)
    raw_mrc = b"CCP4_TEST_BYTES_" * 128
    asset_gz = assets_root / "examples" / "emd_9999.mrc.gz"
    asset_gz.write_bytes(gzip.compress(raw_mrc))
    (assets_root / "examples" / "ignore.json").write_text("{}", encoding="utf-8")
    (assets_root / "examples" / ".hidden.mrc").write_bytes(b"HIDDEN")

    extra_root = tmp_path / "custom_maps"
    extra_root.mkdir()
    extra_map = extra_root / "sample.map"
    extra_map.write_bytes(raw_mrc)

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_map = outside_dir / "secret.mrc"
    outside_map.write_bytes(b"OUTSIDE_SECRET")
    # Symlink escaping configured root must be hidden and rejected.
    escape_link = extra_root / "escape.mrc"
    escape_link.symlink_to(outside_map)

    monkeypatch.setenv("CRYOZETA_ASSETS_DIR", str(assets_root))
    monkeypatch.setenv("CRYOZETA_UI_MAP_ROOTS", str(extra_root))

    store_path = tmp_path / "state" / "jobs.db"
    server, thread = _start_server(store_path, jobs=None)
    port = server.server_port

    try:
        # Empty path lists configured roots only.
        st, body = _request_json(port, "GET", "/api/maps?path=")
        assert st == 200
        root_paths = {entry["path"] for entry in body["entries"]}
        assert str(assets_root.resolve()) in root_paths
        assert str(extra_root.resolve()) in root_paths
        assert all(entry["is_dir"] is True for entry in body["entries"])

        # Listing extra_root returns sample.map and hides outside-root symlink.
        st, body = _request_json(
            port, "GET", f"/api/maps?path={quote(str(extra_root), safe='')}"
        )
        assert st == 200
        assert [e["name"] for e in body["entries"]] == ["sample.map"]
        assert body["entries"][0]["is_dir"] is False

        # Listing assets/examples skips .json and hidden files.
        st, body = _request_json(
            port,
            "GET",
            f"/api/maps?path={quote(str(assets_root / 'examples'), safe='')}",
        )
        assert st == 200
        assert [e["name"] for e in body["entries"]] == ["emd_9999.mrc.gz"]

        # Traversal and outside-root listing are blocked.
        st, _ = _request_json(
            port, "GET", f"/api/maps?path={quote(str(outside_dir), safe='')}"
        )
        assert st == 403
        st, _ = _request_json(
            port,
            "GET",
            f"/api/maps?path={quote(str(extra_root) + '/../outside', safe='')}",
        )
        assert st == 400

        # Resolve gzipped asset map -> opaque scoped URL without .gz suffix, Molstar-decodable.
        st, resolved = _request_json(
            port, "POST", "/api/maps/resolve", body={"path": str(asset_gz)}
        )
        assert st == 200
        assert resolved["map_path"] == str(asset_gz.resolve())
        density = resolved["density"]
        assert density["label"] == "emd_9999.mrc.gz"
        assert density["format"] == "ccp4"
        assert density["is_binary"] is True
        assert density["url"].startswith("/api/maps/file/m_")
        assert density["url"].endswith(".ccp4")

        # Serve with gzip negotiation and without gzip negotiation.
        st, hdrs, gz_body = _request_raw(
            port, "GET", density["url"], headers={"Accept-Encoding": "gzip"}
        )
        assert st == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert gzip.decompress(gz_body) == raw_mrc

        st, hdrs, plain_body = _request_raw(
            port, "GET", density["url"], headers={"Accept-Encoding": "identity"}
        )
        assert st == 200
        assert "content-encoding" not in hdrs
        assert plain_body == raw_mrc

        # Reject outside-root path, outside-root symlink, traversal, and unissued IDs.
        for bad_path, expected_status in (
            (str(outside_map), 403),
            (str(escape_link), 403),
            (str(extra_root) + "/../outside/secret.mrc", 400),
            (str(assets_root / "examples" / "ignore.json"), 400),
        ):
            st, _ = _request_json(
                port, "POST", "/api/maps/resolve", body={"path": bad_path}
            )
            assert st == expected_status

        st, _ = _request_json(port, "GET", f"/api/maps/file/m_{'f' * 24}.ccp4")
        assert st == 404

        # Upload a gzip map, verify uploads root appears in /api/maps and can be resolved!
        st, up = _request_json(
            port,
            "POST",
            "/api/uploads/map",
            body=gzip.compress(raw_mrc),
            headers={"X-CryoZeta-Filename": "uploaded.mrc.gz"},
        )
        assert st == 200
        st, roots_after = _request_json(port, "GET", "/api/maps?path=")
        assert st == 200
        assert any(e["name"] == "uploads" for e in roots_after["entries"])
        st, res_up = _request_json(
            port, "POST", "/api/maps/resolve", body={"path": up["map_path"]}
        )
        assert st == 200
        st, _, decoded = _request_raw(
            port,
            "GET",
            res_up["density"]["url"],
            headers={"Accept-Encoding": "identity"},
        )
        assert st == 200
        assert decoded == raw_mrc
    finally:
        _stop_server(server, thread)

    input_json = assets_root / "input.json"
    input_json.write_text(
        json.dumps(
            [{"map_path": str(asset_gz.relative_to(assets_root)), "sequences": []}]
        )
    )
    # Read-only preview can read configured files but cannot upload or launch.
    ro_server, ro_thread = _start_server(store_path, jobs=None, read_only=True)
    ro_port = ro_server.server_port
    try:
        st, roots = _request_json(ro_port, "GET", "/api/maps?path=")
        assert st == 200
        assert any(
            item["path"] == str(assets_root.resolve()) for item in roots["entries"]
        )
        from urllib.parse import urlencode

        query = urlencode({"path": str(input_json)})
        st, result = _request_json(ro_port, "GET", f"/api/inputs/read?{query}")
        assert st == 200
        assert result["entries"][0]["map_path"] == str(asset_gz.resolve())
        query = urlencode({"path": str(assets_root)})
        st, listing = _request_json(ro_port, "GET", f"/api/inputs?{query}")
        assert st == 200
        assert [item["name"] for item in listing["entries"] if not item["is_dir"]] == [
            "input.json"
        ]
        query = urlencode({"path": str(asset_gz)})
        st, preview = _request_json(ro_port, "GET", f"/api/maps/resolve?{query}")
        assert st == 200
        st, _ = _request_json(
            ro_port, "POST", "/api/maps/resolve", body={"path": str(asset_gz)}
        )
        assert st == 403
        st, _, data = _request_raw(ro_port, "GET", preview["density"]["url"])
        assert st == 200
        assert data
    finally:
        _stop_server(ro_server, ro_thread)


@pytest.mark.parametrize("featurization_error", ["Invalid input features", ""])
def test_inference_reports_failed_entries(tmp_path, monkeypatch, featurization_error):
    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps([{"name": "entry"}]), encoding="utf-8")
    output = tmp_path / "output"
    configs = SimpleNamespace(
        input_json_path=input_json,
        dump_dir=output,
        use_interpolation=False,
        use_mask_filter=False,
        seeds=[101],
        overwrite=False,
    )
    runner = SimpleNamespace(
        stage_name="CryoZeta",
        predict=Mock(side_effect=RuntimeError("Prediction failed")),
    )
    data = {
        "sample_name": "entry",
        "entity_poly_type": {},
        "sample_index": 0,
        "input_feature_dict": {},
        "N_asym": np.int32(1),
        "N_token": np.int32(2),
        "N_atom": np.int32(3),
        "N_msa": np.int32(1),
    }

    class Loader(list):
        pass

    loader = Loader([[(data, None, featurization_error)]])
    loader.dataset = [data]
    monkeypatch.setattr(inference_runner, "InferenceRunner", lambda _: runner)
    monkeypatch.setattr(inference_runner, "seed_everything", lambda **kwargs: None)
    monkeypatch.setattr(
        inference_runner, "get_inference_dataloader", lambda **kwargs: loader
    )
    with pytest.raises(RuntimeError, match="Inference failed for 1"):
        inference_runner.main(configs)
    report = output / "entry" / "CryoZeta" / "ERR" / "entry.txt"
    assert (featurization_error or "Prediction failed") in report.read_text()


def test_combine_fails_when_no_scores_are_available(tmp_path):
    from typer.testing import CliRunner

    input_json = tmp_path / "input.json"
    input_json.write_text(json.dumps([{"name": "entry"}]), encoding="utf-8")
    result = CliRunner().invoke(
        combine.app,
        [
            "--input-json-path",
            str(input_json),
            "--dump-dir",
            str(tmp_path),
            "--num-select",
            "1",
            "--seeds",
            "101",
        ],
    )
    assert result.exit_code == 1
    assert "No structures selected" in result.output


def test_detection_maps_discovery_lazy_gzip_containment_and_launch_wiring(
    tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    # 1. Verify inference_detection json-run defaults save_map_predictions=False
    #    and honors --save-map-predictions when passed.
    captured_configs: list[inference_detection.CryoEMInferenceConfig] = []

    class _FakeDetInference:
        def __init__(self, config):
            self.config = config
            captured_configs.append(config)

        def run_inference(self, **kwargs):
            return kwargs.get("emdb_id")

    monkeypatch.setattr(inference_detection, "CryoEMInference", _FakeDetInference)
    sample_json = tmp_path / "det_input.json"
    (tmp_path / "in.mrc").touch()
    sample_json.write_text(
        json.dumps(
            [
                {
                    "name": "e1",
                    "map_path": str(tmp_path / "in.mrc"),
                    "resolution": 3.0,
                    "contour_level": 0.2,
                }
            ]
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    res_default = runner.invoke(
        inference_detection.app,
        ["json-run", str(sample_json), str(tmp_path / "det_out_default")],
    )
    assert res_default.exit_code == 0, res_default.output
    missing = tmp_path / "in.mrc"
    missing.unlink()
    failed = runner.invoke(
        inference_detection.app,
        ["json-run", str(sample_json), str(tmp_path / "det_out_missing")],
    )
    assert failed.exit_code == 1
    assert "Detection failed for 1 of 1 entries" in failed.output
    missing.touch()
    assert captured_configs[-1].save_map_predictions is False

    res_opt_in = runner.invoke(
        inference_detection.app,
        [
            "json-run",
            str(sample_json),
            str(tmp_path / "det_out_optin"),
            "--save-map-predictions",
        ],
    )
    assert res_opt_in.exit_code == 0, res_opt_in.output
    assert captured_configs[-1].save_map_predictions is True

    # 2. Verify inference_demo.sh documents and forwards --save-map-predictions opt-in only.
    demo_script = Path(__file__).resolve().parents[1] / "inference_demo.sh"
    script_text = demo_script.read_text(encoding="utf-8")
    assert 'cli_save_map_predictions="false"' in script_text
    assert "--save-map-predictions)" in script_text
    assert "CRYOZETA_SAVE_MAP_PREDICTIONS" in script_text
    assert "${em_save_map_predictions_flag}" in script_text

    # 3. End-to-end API tests: discovery (present vs absent), no eager body reads,
    #    on-the-fly gzip transfer for uncompressed .mrc, and strict containment.
    store_path = tmp_path / "state" / "jobs.db"
    workspace_dir = tmp_path / "workspace"
    fake_jobs = FakeJobs(tmp_path / "herdr")
    server, thread = _start_server(
        store_path, workspace_dir=workspace_dir, jobs=fake_jobs, password="pw"
    )
    port = server.server_port

    try:
        st, launch = _request_json(
            port,
            "POST",
            "/api/launch",
            body={
                "entries": [{"name": "with_maps"}, {"name": "no_maps"}],
                "config": {"gpu": "0"},
            },
            password="pw",
        )
        assert st == 200
        session = launch["session"]
        _, launch_args = fake_jobs.launched[session]
        assert "--save-map-predictions" in launch_args

        out_dir = (workspace_dir / "outputs" / session).resolve()
        det_dir = out_dir / "with_maps" / "CryoZeta-Detection"
        det_dir.mkdir(parents=True, exist_ok=True)

        # Write 3 real contained detection maps (2 uncompressed .mrc, 1 .mrc.gz)
        # and 1 outside-root symlink that MUST be rejected!
        ca_raw = b"MRC_CA_PROB_DATA_" * 1024
        bb_raw = b"MRC_BB_PROB_DATA_" * 1024
        c1p_raw = b"MRC_C1P_PROB_DATA" * 1024
        ca_path = det_dir / "with_maps_prot_ca_prb.mrc"
        bb_path = det_dir / "with_maps_prot_bb_prb.mrc"
        c1p_path = det_dir / "with_maps_rdna_c1p_prb.mrc.gz"
        ca_path.write_bytes(ca_raw)
        bb_path.write_bytes(bb_raw)
        c1p_path.write_bytes(gzip.compress(c1p_raw))

        outside_mrc = tmp_path / "outside_sg.mrc"
        outside_mrc.write_bytes(b"SECRET_OUTSIDE_MAP")
        (det_dir / "with_maps_rdna_sg_prb.mrc").symlink_to(outside_mrc)

        # Arbitrary unrecorded .mrc inside CryoZeta-Detection must NOT be exposed.
        (det_dir / "with_maps_random.mrc").write_bytes(b"IGNORED")

        # Old/no-maps entry has CryoZeta-Final only, no detection maps.
        (out_dir / "no_maps" / "CryoZeta-Final").mkdir(parents=True, exist_ok=True)
        (out_dir / "no_maps" / "CryoZeta-Final" / "no_maps_sample_0.cif").write_text(
            _minimal_cif("no_maps_0", 1.0, 2.0, 3.0), encoding="utf-8"
        )

        # Verify GET /api/results never opens/reads detection map bodies (stat-only metadata!).
        original_path_open = Path.open
        opened_det_maps: list[Path] = []

        def tracked_open(self: Path, *args, **kwargs):
            if "_prb.mrc" in self.name:
                opened_det_maps.append(self)
            return original_path_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", tracked_open)
        try:
            st, results = _request_json(
                port, "GET", f"/api/results?session={session}", password="pw"
            )
        finally:
            monkeypatch.setattr(Path, "open", original_path_open)

        assert st == 200
        assert opened_det_maps == []

        e_with, e_without = results["entries"]
        assert e_without["name"] == "no_maps"
        assert e_without["detection_maps"] == []

        det_maps = e_with["detection_maps"]
        assert [m["key"] for m in det_maps] == ["prot_ca", "prot_bb", "rdna_c1p"]
        assert all(m["id"].startswith("d_") for m in det_maps)
        assert all(m["format"] == "ccp4" and m["is_binary"] is True for m in det_maps)
        assert all(not m["url"].split("?")[0].endswith(".gz") for m in det_maps)
        assert det_maps[0]["size_bytes"] == len(ca_raw)
        assert det_maps[0]["default_contour"] == pytest.approx(0.25)
        assert det_maps[2]["default_contour"] == pytest.approx(0.20)

        # Fetch uncompressed .mrc detection map WITH Accept-Encoding: gzip -> compressed on the fly!
        st, hdrs, gz_body = _request_raw(
            port,
            "GET",
            det_maps[0]["url"],
            headers={"Accept-Encoding": "gzip, deflate"},
            password="pw",
        )
        assert st == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert "accept-encoding" in hdrs.get("vary", "").lower()
        assert hdrs.get("x-original-size") == str(len(ca_raw))
        assert len(gz_body) < len(ca_raw)
        assert gzip.decompress(gz_body) == ca_raw

        # Fetch uncompressed .mrc detection map WITHOUT Accept-Encoding: gzip -> raw bytes!
        st, hdrs, raw_body = _request_raw(
            port,
            "GET",
            det_maps[0]["url"],
            headers={"Accept-Encoding": "identity"},
            password="pw",
        )
        assert st == 200
        assert "content-encoding" not in hdrs
        assert "accept-encoding" in hdrs.get("vary", "").lower()
        assert raw_body == ca_raw

        # Fetch pre-gzipped .mrc.gz detection map with & without gzip negotiation.
        st, hdrs, c1p_gz = _request_raw(
            port,
            "GET",
            det_maps[2]["url"],
            headers={"Accept-Encoding": "gzip"},
            password="pw",
        )
        assert st == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert gzip.decompress(c1p_gz) == c1p_raw

        st, hdrs, c1p_plain = _request_raw(
            port,
            "GET",
            det_maps[2]["url"],
            headers={"Accept-Encoding": "identity"},
            password="pw",
        )
        assert st == 200
        assert "content-encoding" not in hdrs
        assert c1p_plain == c1p_raw

        # Post-manifest symlink swap outside output_dir is rejected with 404 on fetch!
        bb_path.unlink()
        bb_path.symlink_to(outside_mrc)
        st, _ = _request_json(port, "GET", det_maps[1]["url"], password="pw")
        assert st == 404
    finally:
        _stop_server(server, thread)

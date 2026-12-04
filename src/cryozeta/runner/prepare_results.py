# Copyright (C) 2026 KiharaLab, Purdue University
# SPDX-License-Identifier: GPL-3.0-or-later

"""Result manifest, safe artifact serving, support-point CIF export, and map uploads."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import stat
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote
from uuid import uuid4

from cryozeta.utils.paths import get_assets_dir, resolve_asset_path

if TYPE_CHECKING:
    from cryozeta.runner.prepare_job_store import JobRecord

# Longest extensions first so compound suffixes (.mrc.gz) match before simple ones.
ALLOWED_MAP_EXTENSIONS = (
    ".mrc.gz",
    ".map.gz",
    ".ccp4.gz",
    ".mrc",
    ".map",
    ".ccp4",
)

DEFAULT_MAX_MAP_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
STREAM_CHUNK_SIZE = 256 * 1024  # 256 KiB
MAX_LEGACY_PDB_BYTES = 64 * 1024 * 1024  # 64 MiB

ARTIFACT_PATH_RE = re.compile(r"^/api/results/file/([sdp]_[0-9a-f]{24})\.(cif|ccp4)$")
MAP_FILE_PATH_RE = re.compile(r"^/api/maps/file/(m_[0-9a-f]{24})\.ccp4$")
_SAMPLE_RE = re.compile(r"_sample_([0-9]+)(_wounresol)?\.cif$")
_SEED_RE = re.compile(r"^seed_([0-9]+)$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PDB_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)")

_STAGE_ORDER = ("CryoZeta", "CryoZeta-Interpolate")
_FITTED_PRED_DIRS = (
    ("predictions_superimposed", "Superimposed"),
    ("predictions_svd_0.8", "SVD 0.8"),
    ("predictions_svd_0.4", "SVD 0.4"),
    ("predictions_teaser", "TEASER++"),
    ("predictions_vesper", "VESPER"),
)
_KNOWN_ENTRY_SUBDIRS = frozenset(
    {"CryoZeta-Final", "CryoZeta-Detection", "CryoZeta", "CryoZeta-Interpolate"}
)
_DETECTION_MAPS: tuple[tuple[str, str, str, float], ...] = (
    ("prot_ca", "_prot_ca_prb.mrc", "Protein C\u03b1 probability", 0.25),
    ("prot_bb", "_prot_bb_prb.mrc", "Protein backbone probability", 0.25),
    ("rdna_c1p", "_rdna_c1p_prb.mrc", "RNA/DNA C1' probability", 0.20),
    ("rdna_sg", "_rdna_sg_prb.mrc", "RNA/DNA sugar probability", 0.20),
)


def max_map_upload_bytes() -> int:
    raw = os.environ.get("CRYOZETA_MAX_MAP_UPLOAD_BYTES", "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_MAX_MAP_UPLOAD_BYTES


def match_allowed_map_extension(filename: str) -> str | None:
    lower = filename.lower()
    for ext in ALLOWED_MAP_EXTENSIONS:
        if lower.endswith(ext):
            return ext
    return None


def _is_safe_entry_name(name: Any) -> bool:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    return not any(ord(ch) < 32 for ch in name)


def _clean_contour_level(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _resolve_input_map_path(map_path: str, json_path: Path) -> str:
    path = Path(map_path).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    if path.parts and path.parts[0] == "assets":
        return str(resolve_asset_path(path).resolve())
    return str((json_path.parent / path).resolve())


def extract_input_entries(entries: list[Any], json_path: Path) -> list[dict[str, Any]]:
    """Extract sanitized per-entry metadata explicitly submitted at job launch."""
    recorded: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not _is_safe_entry_name(name) or name in seen_names:
            continue
        seen_names.add(name)
        raw_map = item.get("map_path")
        resolved_map: str | None = None
        if isinstance(raw_map, str) and raw_map.strip():
            resolved_map = _resolve_input_map_path(raw_map.strip(), json_path)
        recorded.append(
            {
                "name": name,
                "contour_level": _clean_contour_level(item.get("contour_level")),
                "map_path": resolved_map,
            }
        )
    return recorded


def _quote_cif_token(token: str) -> str:
    if not token:
        return "?"
    if "'" in token:
        return f'"{token}"'
    if any(ch.isspace() for ch in token) or token.startswith(("_", "#", "$", '"')):
        return f"'{token}'"
    return token


def _coords_to_rows(coords: Any) -> list[tuple[float, float, float]]:
    if coords is None:
        return []
    if hasattr(coords, "detach"):
        coords = coords.detach().cpu().numpy()
    if hasattr(coords, "tolist"):
        coords = coords.tolist()
    rows: list[tuple[float, float, float]] = []
    for point in coords:
        if len(point) < 3:
            continue
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            rows.append((x, y, z))
    return rows


def format_support_points_cif(
    groups: Sequence[tuple[Any, str, str]],
    *,
    entry_id: str = "support_points",
) -> str:
    """Format 3D support point groups as a standard mmCIF point cloud."""
    clean_entry = (
        re.sub(r"[^A-Za-z0-9_.-]+", "_", entry_id).strip("_") or "support_points"
    )
    lines: list[str] = []
    atom_id = 0
    entity_idx = 0
    for coords, atom_name, chain_id in groups:
        rows = _coords_to_rows(coords)
        if not rows:
            continue
        entity_idx += 1
        atom_tok = _quote_cif_token(atom_name)
        chain_tok = _quote_cif_token(chain_id)
        for seq_idx, (x, y, z) in enumerate(rows, start=1):
            atom_id += 1
            lines.append(
                f"HETATM {atom_id} C {atom_tok} . SUP {chain_tok} {entity_idx} . ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 {seq_idx} SUP {chain_tok} {atom_tok} 1"
            )
    if atom_id == 0:
        return ""
    header = [
        f"data_{clean_entry}",
        f"_entry.id {clean_entry}",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    return "\n".join([*header, *lines]) + "\n"


def write_support_points_cif(
    output_path: Path | str,
    groups: Sequence[tuple[Any, str, str]],
    *,
    entry_id: str = "support_points",
) -> Path | None:
    """Atomically write support points to a safe mmCIF file."""
    content = format_support_points_cif(groups, entry_id=entry_id)
    if not content:
        return None
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.name}.{uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def parse_pdb_coords(pdb_path: Path) -> list[tuple[float, float, float]]:
    """Safely parse 3D coordinates from plain-text PDB ATOM/HETATM records."""
    st = pdb_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Support-point PDB is not a regular file")
    if st.st_size > MAX_LEGACY_PDB_BYTES:
        raise ValueError("Support-point PDB exceeds maximum allowed size")

    coords: list[tuple[float, float, float]] = []
    with pdb_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            parsed = _parse_pdb_coord_line(line)
            if parsed is not None:
                coords.append(parsed)
    return coords


def _parse_pdb_coord_line(line: str) -> tuple[float, float, float] | None:
    # Fast path: standard PDB columns 31-54 (0-indexed 30:54) when not shifted
    # by >9999 residue overflow in write_coords_to_pdb.
    if len(line) >= 54:
        resseq_field = line[22:30]
        if resseq_field.endswith("    "):
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                    return (x, y, z)
            except ValueError:
                pass
    # Fallback for overflowed residue/atom numbers written by write_coords_to_pdb:
    # match the three coordinate floats preceding occupancy/B-factor.
    parts = line.split()
    if len(parts) >= 8:
        # Find the first 3 consecutive float-like tokens after chain/resseq
        # (write_coords_to_pdb emits: ATOM <id> <atom> <res> <chain+resseq> <x> <y> <z> 1.00 0.00 C)
        float_runs = _PDB_FLOAT_RE.findall(line[22:])
        if len(float_runs) >= 4:
            # First token is resseq (integer); coordinates are the next 3 decimals.
            for idx in range(len(float_runs) - 2):
                if (
                    "." in float_runs[idx]
                    and "." in float_runs[idx + 1]
                    and "." in float_runs[idx + 2]
                ):
                    try:
                        x = float(float_runs[idx])
                        y = float(float_runs[idx + 1])
                        z = float(float_runs[idx + 2])
                        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                            return (x, y, z)
                    except ValueError:
                        break
    return None


def _resolve_contained_dir(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if resolved == root or not resolved.is_relative_to(root):
        return None
    try:
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        return None
    return resolved


def _resolve_contained_file(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    try:
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return resolved


def _resolve_regular_file(path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return resolved


def _make_artifact_id(prefix: str, key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def _artifact_url(session: str, artifact_id: str, ext: str) -> str:
    return f"/api/results/file/{artifact_id}.{ext}?session={quote(session, safe='')}"


def _cif_sort_key(path: Path) -> tuple[int, int, int, str]:
    match = _SAMPLE_RE.search(path.name)
    if match:
        sample_idx = int(match.group(1))
        is_wounresol = 1 if match.group(2) else 0
        return (0, sample_idx, is_wounresol, path.name)
    return (1, 0, 0, path.name)


def _format_sample_suffix(path: Path) -> str:
    match = _SAMPLE_RE.search(path.name)
    if match:
        rank = int(match.group(1)) + 1
        extra = " (resolved only)" if match.group(2) else ""
        return f"#{rank}{extra}"
    return path.stem


def _seed_sort_key(path: Path) -> tuple[int, int, str]:
    match = _SEED_RE.match(path.name)
    if match:
        return (0, int(match.group(1)), path.name)
    return (1, 0, path.name)


def _iter_seed_dirs(stage_dir: Path, output_root: Path) -> list[tuple[str, Path]]:
    try:
        children = list(stage_dir.iterdir())
    except OSError:
        return []
    seeds: list[Path] = []
    for child in children:
        if not child.name.startswith("seed_"):
            continue
        resolved = _resolve_contained_dir(child, output_root)
        if resolved is not None:
            seeds.append(child)
    seeds.sort(key=_seed_sort_key)
    return [(child.name.removeprefix("seed_"), child) for child in seeds]


def _list_contained_cifs(directory: Path, output_root: Path) -> list[Path]:
    if _resolve_contained_dir(directory, output_root) is None:
        return []
    try:
        candidates = [
            child
            for child in directory.iterdir()
            if child.name.lower().endswith(".cif") and not child.name.startswith(".")
        ]
    except OSError:
        return []
    valid: list[Path] = []
    for candidate in candidates:
        resolved = _resolve_contained_file(candidate, output_root)
        if resolved is not None:
            valid.append(candidate)
    valid.sort(key=_cif_sort_key)
    return valid


def _discover_legacy_entries(output_root: Path) -> list[dict[str, Any]]:
    """Discover entry names in output_dir for legacy DB rows without input_entries."""
    try:
        children = sorted(output_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for child in children:
        if not _is_safe_entry_name(child.name):
            continue
        resolved_child = _resolve_contained_dir(child, output_root)
        if resolved_child is None:
            continue
        try:
            subnames = {p.name for p in resolved_child.iterdir()}
        except OSError:
            continue
        if subnames & _KNOWN_ENTRY_SUBDIRS:
            entries.append(
                {
                    "name": child.name,
                    "contour_level": None,
                    "map_path": None,
                }
            )
    return entries


def _build_entry_results(
    session: str,
    entry_meta: dict[str, Any],
    output_root: Path | None,
    manifest: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    name = entry_meta["name"]
    contour_level = _clean_contour_level(entry_meta.get("contour_level"))
    structures: list[dict[str, str]] = []
    raw_structures: list[dict[str, str]] = []
    support_points: list[dict[str, str]] = []
    detection_maps: list[dict[str, Any]] = []
    density: dict[str, Any] | None = None

    # Density map: ONLY offer the map explicitly recorded as job input.
    recorded_map = entry_meta.get("map_path")
    if isinstance(recorded_map, str) and recorded_map:
        map_ext = match_allowed_map_extension(recorded_map)
        if map_ext is not None:
            resolved_map = _resolve_regular_file(Path(recorded_map))
            if resolved_map is not None:
                artifact_id = _make_artifact_id(
                    "d", f"{session}\0density\0{name}\0{resolved_map}"
                )
                download_name = resolved_map.name
                if download_name.lower().endswith(".gz"):
                    download_name = download_name[:-3]
                manifest[artifact_id] = {
                    "kind": "density",
                    "ext": "ccp4",
                    "entry_name": name,
                    "path": str(resolved_map),
                    "download_name": download_name,
                }
                density = {
                    "label": resolved_map.name,
                    "url": _artifact_url(session, artifact_id, "ccp4"),
                    "format": "ccp4",
                    "is_binary": True,
                }

    if output_root is not None and _is_safe_entry_name(name):
        entry_dir = _resolve_contained_dir(output_root / name, output_root)
    else:
        entry_dir = None

    if entry_dir is not None and output_root is not None:
        # 1. Final combined fitted CIFs (highest preference).
        for cif_path in _list_contained_cifs(entry_dir / "CryoZeta-Final", output_root):
            resolved = _resolve_contained_file(cif_path, output_root)
            if resolved is None:
                continue
            rel = resolved.relative_to(output_root).as_posix()
            artifact_id = _make_artifact_id("s", f"{session}\0structure\0{rel}")
            manifest[artifact_id] = {
                "kind": "structure",
                "ext": "cif",
                "entry_name": name,
                "path": str(resolved),
                "download_name": cif_path.name,
            }
            structures.append(
                {
                    "label": f"Final {_format_sample_suffix(cif_path)}",
                    "url": _artifact_url(session, artifact_id, "cif"),
                }
            )

        # Gather stage + seed directories once for structures and support points.
        stage_seeds: list[tuple[str, list[tuple[str, Path]]]] = []
        for stage in _STAGE_ORDER:
            stage_dir = _resolve_contained_dir(entry_dir / stage, output_root)
            if stage_dir is None:
                continue
            seeds = _iter_seed_dirs(stage_dir, output_root)
            if seeds:
                stage_seeds.append((stage, seeds))

        # 2. Per-stage fitted CIFs ordered by method quality (Superimposed first,
        # then SVD 0.8, SVD 0.4, TEASER++, VESPER). Raw unfitted CIFs go last.
        for pred_dir_name, method_label in _FITTED_PRED_DIRS:
            for stage, seeds in stage_seeds:
                multi_seed = len(seeds) > 1
                for seed_label, seed_dir in seeds:
                    for cif_path in _list_contained_cifs(
                        seed_dir / pred_dir_name, output_root
                    ):
                        resolved = _resolve_contained_file(cif_path, output_root)
                        if resolved is None:
                            continue
                        rel = resolved.relative_to(output_root).as_posix()
                        artifact_id = _make_artifact_id(
                            "s", f"{session}\0structure\0{rel}"
                        )
                        manifest[artifact_id] = {
                            "kind": "structure",
                            "ext": "cif",
                            "entry_name": name,
                            "path": str(resolved),
                            "download_name": cif_path.name,
                        }
                        seed_part = f" (seed {seed_label})" if multi_seed else ""
                        structures.append(
                            {
                                "label": (
                                    f"{stage}{seed_part} / {method_label} "
                                    f"{_format_sample_suffix(cif_path)}"
                                ),
                                "url": _artifact_url(session, artifact_id, "cif"),
                            }
                        )

        # 3. Raw (unfitted) CIFs, placed after all fitted CIFs and clearly distinguished.
        for stage, seeds in stage_seeds:
            multi_seed = len(seeds) > 1
            for seed_label, seed_dir in seeds:
                for cif_path in _list_contained_cifs(
                    seed_dir / "predictions", output_root
                ):
                    resolved = _resolve_contained_file(cif_path, output_root)
                    if resolved is None:
                        continue
                    rel = resolved.relative_to(output_root).as_posix()
                    artifact_id = _make_artifact_id("s", f"{session}\0structure\0{rel}")
                    manifest[artifact_id] = {
                        "kind": "structure",
                        "ext": "cif",
                        "entry_name": name,
                        "path": str(resolved),
                        "download_name": cif_path.name,
                    }
                    seed_part = f" (seed {seed_label})" if multi_seed else ""
                    raw_structures.append(
                        {
                            "label": (
                                f"{stage}{seed_part} / Raw (unfitted) "
                                f"{_format_sample_suffix(cif_path)}"
                            ),
                            "url": _artifact_url(session, artifact_id, "cif"),
                        }
                    )
        structures.extend(raw_structures)

        # 4. Support points (selected + detected, strictly non-pickle!).
        selected_candidates: list[tuple[str, str, bool, Path]] = []
        fallback_detected_cif: Path | None = None
        for stage, seeds in stage_seeds:
            multi_seed = len(seeds) > 1
            for seed_label, seed_dir in seeds:
                sp_dir = _resolve_contained_dir(
                    seed_dir / "support_points", output_root
                )
                if sp_dir is None:
                    continue
                sel_path = _resolve_contained_file(
                    sp_dir / f"{name}_selected_support_points.cif", output_root
                )
                if sel_path is not None:
                    selected_candidates.append(
                        (stage, seed_label, multi_seed, sel_path)
                    )
                if fallback_detected_cif is None:
                    det_path = _resolve_contained_file(
                        sp_dir / f"{name}_detected_support_points.cif", output_root
                    )
                    if det_path is not None:
                        fallback_detected_cif = det_path

        multi_selected = len(selected_candidates) > 1
        for stage, seed_label, multi_seed, sel_path in selected_candidates:
            rel = sel_path.relative_to(output_root).as_posix()
            artifact_id = _make_artifact_id("p", f"{session}\0support_cif\0{rel}")
            manifest[artifact_id] = {
                "kind": "support_points_cif",
                "ext": "cif",
                "entry_name": name,
                "path": str(sel_path),
                "download_name": sel_path.name,
            }
            if multi_selected:
                seed_part = f", seed {seed_label}" if multi_seed else ""
                label = f"Selected support points ({stage}{seed_part})"
            else:
                label = "Selected support points"
            support_points.append(
                {
                    "label": label,
                    "url": _artifact_url(session, artifact_id, "cif"),
                }
            )

        # Detected support points: prefer opt-in mmCIF from detection, then
        # inference-exported detected mmCIF, then safe plain-text PDB conversion
        # of CryoZeta-Detection/{name}_CA.pdb and {name}_C1P.pdb.
        det_dir = _resolve_contained_dir(entry_dir / "CryoZeta-Detection", output_root)
        det_cif: Path | None = None
        if det_dir is not None:
            det_cif = _resolve_contained_file(
                det_dir / f"{name}_detected_support_points.cif", output_root
            )
        if det_cif is None:
            det_cif = fallback_detected_cif

        if det_cif is not None:
            rel = det_cif.relative_to(output_root).as_posix()
            artifact_id = _make_artifact_id("p", f"{session}\0support_cif\0{rel}")
            manifest[artifact_id] = {
                "kind": "support_points_cif",
                "ext": "cif",
                "entry_name": name,
                "path": str(det_cif),
                "download_name": det_cif.name,
            }
            support_points.append(
                {
                    "label": "Detected support points",
                    "url": _artifact_url(session, artifact_id, "cif"),
                }
            )
        elif det_dir is not None:
            pdb_sources: list[dict[str, str]] = []
            ca_pdb = _resolve_contained_file(det_dir / f"{name}_CA.pdb", output_root)
            if ca_pdb is not None:
                pdb_sources.append(
                    {"path": str(ca_pdb), "atom_name": "CA", "chain_id": "A"}
                )
            c1p_pdb = _resolve_contained_file(det_dir / f"{name}_C1P.pdb", output_root)
            if c1p_pdb is not None:
                pdb_sources.append(
                    {"path": str(c1p_pdb), "atom_name": "C1'", "chain_id": "B"}
                )
            if pdb_sources:
                rel_key = "|".join(
                    Path(src["path"]).relative_to(output_root).as_posix()
                    for src in pdb_sources
                )
                artifact_id = _make_artifact_id(
                    "p", f"{session}\0support_pdb\0{rel_key}"
                )
                manifest[artifact_id] = {
                    "kind": "support_points_pdb",
                    "ext": "cif",
                    "entry_name": name,
                    "sources": pdb_sources,
                    "download_name": f"{name}_detected_support_points.cif",
                }
                support_points.append(
                    {
                        "label": "Detected support points",
                        "url": _artifact_url(session, artifact_id, "cif"),
                    }
                )

        # 5. Optional detection predicted probability maps (metadata only; lazy fetched on toggle).
        if det_dir is not None:
            for key, suffix, label, default_contour in _DETECTION_MAPS:
                resolved_det_map: Path | None = None
                for candidate_name in (f"{name}{suffix}", f"{name}{suffix}.gz"):
                    resolved_det_map = _resolve_contained_file(
                        det_dir / candidate_name, output_root
                    )
                    if resolved_det_map is not None:
                        break
                if resolved_det_map is None:
                    continue
                try:
                    size_bytes = resolved_det_map.stat().st_size
                except OSError:
                    continue
                rel = resolved_det_map.relative_to(output_root).as_posix()
                artifact_id = _make_artifact_id("d", f"{session}\0detection_map\0{rel}")
                download_name = resolved_det_map.name
                if download_name.lower().endswith(".gz"):
                    download_name = download_name[:-3]
                manifest[artifact_id] = {
                    "kind": "detection_map",
                    "ext": "ccp4",
                    "entry_name": name,
                    "path": str(resolved_det_map),
                    "download_name": download_name,
                }
                detection_maps.append(
                    {
                        "id": artifact_id,
                        "key": key,
                        "label": label,
                        "url": _artifact_url(session, artifact_id, "ccp4"),
                        "format": "ccp4",
                        "is_binary": True,
                        "size_bytes": size_bytes,
                        "default_contour": default_contour,
                    }
                )

    return {
        "name": name,
        "contour_level": contour_level,
        "structures": structures,
        "density": density,
        "detection_maps": detection_maps,
        "support_points": support_points,
    }


def build_job_results(
    record: JobRecord,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build the GET /api/results response payload and per-job artifact manifest."""
    try:
        output_root = Path(record.output_dir).resolve(strict=True)
        if not output_root.is_dir():
            output_root = None
    except OSError:
        output_root = None

    if record.input_entries is not None:
        entry_metas = [
            entry
            for entry in record.input_entries
            if isinstance(entry, dict) and _is_safe_entry_name(entry.get("name"))
        ]
    elif output_root is not None:
        entry_metas = _discover_legacy_entries(output_root)
    else:
        entry_metas = []

    manifest: dict[str, dict[str, Any]] = {}
    entries = [
        _build_entry_results(record.session, meta, output_root, manifest)
        for meta in entry_metas
    ]
    return {"entries": entries}, manifest


def _client_accepts_gzip(header: str | None) -> bool:
    if not header:
        return False
    for raw_part in header.split(","):
        part = raw_part.strip()
        if not part:
            continue
        pieces = [p.strip() for p in part.split(";")]
        encoding = pieces[0].lower()
        if encoding != "gzip":
            continue
        q_val = 1.0
        for param in pieces[1:]:
            if param.lower().startswith("q="):
                try:
                    q_val = float(param[2:].strip())
                except ValueError:
                    q_val = 0.0
        if q_val > 0.0:
            return True
    return False


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def _safe_header_filename(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return cleaned or fallback


def _is_recorded_input_map(
    record: JobRecord, entry_name: str, resolved_path: Path
) -> bool:
    if record.input_entries is None:
        return False
    for entry in record.input_entries:
        if not isinstance(entry, dict) or entry.get("name") != entry_name:
            continue
        recorded_map = entry.get("map_path")
        if not isinstance(recorded_map, str) or not recorded_map:
            return False
        if match_allowed_map_extension(recorded_map) is None:
            return False
        expected = _resolve_regular_file(Path(recorded_map))
        return expected is not None and expected == resolved_path
    return False


def _stream_file(handler: Any, path: Path) -> None:
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(STREAM_CHUNK_SIZE):
                handler.wfile.write(chunk)
        handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True


def _stream_file_gzipped(handler: Any, path: Path) -> None:
    compressor = zlib.compressobj(level=1, wbits=16 + zlib.MAX_WBITS)
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(STREAM_CHUNK_SIZE):
                compressed = compressor.compress(chunk)
                if compressed:
                    handler.wfile.write(compressed)
        tail = compressor.flush()
        if tail:
            handler.wfile.write(tail)
        handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True


def _serve_density_file(
    handler: Any,
    target: Path,
    download_name: str,
    *,
    fallback_id: str,
) -> None:
    if download_name.lower().endswith(".gz"):
        download_name = download_name[:-3] or f"{fallback_id}.ccp4"
    try:
        gzipped = _is_gzip_file(target)
        size = target.stat().st_size
    except OSError:
        handler._respond(404, error="Artifact not found")
        return

    accepts_gzip = _client_accepts_gzip(handler.headers.get("Accept-Encoding"))

    if gzipped:
        if accepts_gzip:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/octet-stream")
            handler.send_header("Content-Encoding", "gzip")
            handler.send_header("Vary", "Accept-Encoding")
            handler.send_header("Cache-Control", "no-store")
            handler.send_header(
                "Content-Disposition", f'inline; filename="{download_name}"'
            )
            handler.send_header("Content-Length", str(size))
            handler.end_headers()
            _stream_file(handler, target)
            return

        # Client does not advertise gzip support: decompress on the fly.
        # Peek the first chunk before writing 200 headers so bad gzip fails cleanly.
        headers_sent = False
        try:
            with gzip.open(target, "rb") as gz:
                first_chunk = gz.read(STREAM_CHUNK_SIZE)
                handler.close_connection = True
                handler.send_response(200)
                handler.send_header("Content-Type", "application/octet-stream")
                handler.send_header("Vary", "Accept-Encoding")
                handler.send_header("Cache-Control", "no-store")
                handler.send_header("Connection", "close")
                handler.send_header(
                    "Content-Disposition", f'inline; filename="{download_name}"'
                )
                handler.end_headers()
                headers_sent = True
                if first_chunk:
                    handler.wfile.write(first_chunk)
                while chunk := gz.read(STREAM_CHUNK_SIZE):
                    handler.wfile.write(chunk)
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            handler.close_connection = True
        except (OSError, EOFError) as exc:
            if not headers_sent:
                handler._respond(500, error=f"Failed to decode gzip density map: {exc}")
            else:
                handler.close_connection = True
        return

    if accepts_gzip:
        handler.close_connection = True
        handler.send_response(200)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Encoding", "gzip")
        handler.send_header("Vary", "Accept-Encoding")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.send_header("X-Original-Size", str(size))
        handler.send_header(
            "Content-Disposition", f'inline; filename="{download_name}"'
        )
        handler.end_headers()
        _stream_file_gzipped(handler, target)
        return

    handler.send_response(200)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("Vary", "Accept-Encoding")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Disposition", f'inline; filename="{download_name}"')
    handler.send_header("Content-Length", str(size))
    handler.end_headers()
    _stream_file(handler, target)


def serve_result_artifact(
    handler: Any,
    record: JobRecord,
    manifest: dict[str, dict[str, Any]] | None,
    artifact_id: str,
    ext: str,
) -> None:
    """Serve a single artifact strictly resolved from a job's issued result manifest."""
    if not manifest or artifact_id not in manifest:
        handler._respond(404, error="Unknown artifact")
        return
    item = manifest[artifact_id]
    if not isinstance(item, dict) or item.get("ext") != ext:
        handler._respond(404, error="Unknown artifact")
        return

    kind = item.get("kind")
    download_name = _safe_header_filename(
        str(item.get("download_name") or f"{artifact_id}.{ext}"),
        f"{artifact_id}.{ext}",
    )

    if kind in {"structure", "support_points_cif"}:
        try:
            output_root = Path(record.output_dir).resolve(strict=True)
        except OSError:
            handler._respond(404, error="Artifact not found")
            return
        raw_path = item.get("path")
        if not isinstance(raw_path, str):
            handler._respond(404, error="Artifact not found")
            return
        target = _resolve_contained_file(Path(raw_path), output_root)
        if target is None:
            handler._respond(404, error="Artifact not found")
            return
        size = target.stat().st_size
        handler.send_response(200)
        handler.send_header("Content-Type", "chemical/x-mmcif; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header(
            "Content-Disposition", f'inline; filename="{download_name}"'
        )
        handler.send_header("Content-Length", str(size))
        handler.end_headers()
        _stream_file(handler, target)
        return

    if kind == "support_points_pdb":
        try:
            output_root = Path(record.output_dir).resolve(strict=True)
        except OSError:
            handler._respond(404, error="Artifact not found")
            return
        sources = item.get("sources")
        if not isinstance(sources, list) or not sources:
            handler._respond(404, error="Artifact not found")
            return
        groups: list[tuple[list[tuple[float, float, float]], str, str]] = []
        for src in sources:
            if not isinstance(src, dict) or not isinstance(src.get("path"), str):
                handler._respond(404, error="Artifact not found")
                return
            target = _resolve_contained_file(Path(src["path"]), output_root)
            if target is None:
                handler._respond(404, error="Artifact not found")
                return
            try:
                coords = parse_pdb_coords(target)
            except (OSError, ValueError) as exc:
                handler._respond(500, error=f"Failed to read support points: {exc}")
                return
            groups.append(
                (
                    coords,
                    str(src.get("atom_name") or "CA"),
                    str(src.get("chain_id") or "A"),
                )
            )
        cif_text = format_support_points_cif(
            groups, entry_id=str(item.get("entry_name") or "support_points")
        )
        if not cif_text:
            handler._respond(404, error="No support points found")
            return
        body = cif_text.encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "chemical/x-mmcif; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header(
            "Content-Disposition", f'inline; filename="{download_name}"'
        )
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        return

    if kind == "density":
        raw_path = item.get("path")
        entry_name = item.get("entry_name")
        if not isinstance(raw_path, str) or not isinstance(entry_name, str):
            handler._respond(404, error="Artifact not found")
            return
        target = _resolve_regular_file(Path(raw_path))
        if target is None or not _is_recorded_input_map(record, entry_name, target):
            handler._respond(404, error="Artifact not found")
            return
        _serve_density_file(handler, target, download_name, fallback_id=artifact_id)
        return

    if kind == "detection_map":
        try:
            output_root = Path(record.output_dir).resolve(strict=True)
        except OSError:
            handler._respond(404, error="Artifact not found")
            return
        raw_path = item.get("path")
        if not isinstance(raw_path, str):
            handler._respond(404, error="Artifact not found")
            return
        target = _resolve_contained_file(Path(raw_path), output_root)
        if target is None or match_allowed_map_extension(target.name) is None:
            handler._respond(404, error="Artifact not found")
            return
        _serve_density_file(handler, target, download_name, fallback_id=artifact_id)
        return

    handler._respond(404, error="Unknown artifact")


def sanitize_upload_filename(raw_header: str | None) -> tuple[str, str]:
    """Validate URI-encoded X-CryoZeta-Filename and return (safe_stem, ext)."""
    if not raw_header or not raw_header.strip():
        raise ValueError("X-CryoZeta-Filename header is required")
    decoded = unquote(raw_header).strip()
    if not decoded:
        raise ValueError("X-CryoZeta-Filename header is required")
    if (
        "\x00" in decoded
        or "/" in decoded
        or "\\" in decoded
        or ".." in decoded
        or any(ord(ch) < 32 for ch in decoded)
    ):
        raise ValueError("Invalid map filename")
    ext = match_allowed_map_extension(decoded)
    if ext is None:
        raise ValueError(
            "Unsupported map format; expected .mrc, .map, or .ccp4 (optionally .gz)"
        )
    raw_stem = decoded[: -len(ext)]
    if not raw_stem or not raw_stem.strip("."):
        raise ValueError("Invalid map filename")
    safe_stem = _SAFE_STEM_RE.sub("_", raw_stem).strip("._")[:64] or "map"
    return safe_stem, ext


def get_allowed_map_roots(uploads_dir: Path) -> list[tuple[str, Path]]:
    """Return existing configured map root directories (assets, uploads, env roots)."""
    candidates: list[tuple[str, Path]] = []
    candidates.append(("assets", get_assets_dir()))
    candidates.append(("uploads", uploads_dir))
    raw_extra = os.environ.get("CRYOZETA_UI_MAP_ROOTS", "")
    for item in raw_extra.split(os.pathsep):
        cleaned = item.strip()
        if not cleaned:
            continue
        extra_path = Path(cleaned).expanduser()
        candidates.append((extra_path.name or str(extra_path), extra_path))

    roots: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for label, candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_dir() or resolved in seen:
            continue
        seen.add(resolved)
        roots.append((label, resolved))
    return roots


def _find_containing_root(path: Path, roots: list[tuple[str, Path]]) -> Path | None:
    for _, root in roots:
        if path.is_relative_to(root):
            return root
    return None


def _has_traversal_components(raw_path: str) -> bool:
    if "\x00" in raw_path or any(ord(ch) < 32 for ch in raw_path):
        return True
    return ".." in Path(raw_path.replace("\\", "/")).parts


def list_server_maps(
    raw_path: str | None, uploads_dir: Path, *, json_files: bool = False
) -> tuple[int, dict[str, Any]]:
    """List configured roots or browse map or JSON files inside an allowed directory."""
    roots = get_allowed_map_roots(uploads_dir)
    if not raw_path or not raw_path.strip():
        return (
            200,
            {
                "entries": [
                    {"name": name, "path": str(root), "is_dir": True}
                    for name, root in roots
                ]
            },
        )

    cleaned = raw_path.strip()
    if _has_traversal_components(cleaned):
        return 400, {"error": "Invalid directory path"}

    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        if candidate.parts and candidate.parts[0] == "assets":
            candidate = resolve_asset_path(candidate)
        else:
            return 403, {"error": "Path is outside configured map directories"}

    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return 404, {"error": "Directory not found"}

    containing_root = _find_containing_root(resolved, roots)
    if containing_root is None:
        return 403, {"error": "Path is outside configured map directories"}
    if not resolved.is_dir():
        return 400, {"error": "Path is not a directory"}

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    try:
        children = list(resolved.iterdir())
    except OSError as exc:
        return 500, {"error": f"Unable to read directory: {exc}"}

    for child in children:
        if child.name.startswith("."):
            continue
        try:
            child_resolved = child.resolve(strict=True)
            st = child_resolved.stat()
        except OSError:
            continue
        # Reject symlinks that escape the configured root.
        if not child_resolved.is_relative_to(containing_root):
            continue
        if stat.S_ISDIR(st.st_mode):
            dirs.append(
                {
                    "name": child.name,
                    "path": str(child_resolved),
                    "is_dir": True,
                }
            )
        elif stat.S_ISREG(st.st_mode) and (
            child_resolved.suffix.lower() == ".json"
            if json_files
            else match_allowed_map_extension(child_resolved.name) is not None
        ):
            files.append(
                {
                    "name": child.name,
                    "path": str(child_resolved),
                    "is_dir": False,
                }
            )

    dirs.sort(key=lambda item: item["name"].lower())
    files.sort(key=lambda item: item["name"].lower())
    return 200, {"entries": [*dirs, *files]}


def read_server_input(raw_path: str, uploads_dir: Path) -> tuple[int, dict[str, Any]]:
    """Import a bounded CryoZeta input document from the configured roots."""
    if not raw_path or _has_traversal_components(raw_path):
        return 400, {"error": "Invalid JSON path"}
    try:
        path = Path(raw_path).resolve(strict=True)
        if _find_containing_root(path, get_allowed_map_roots(uploads_dir)) is None:
            return 403, {"error": "Path is outside configured input directories"}
        if path.suffix.lower() != ".json" or not path.is_file():
            return 400, {"error": "Select a JSON file"}
        limit = 16 * 1024 * 1024
        with path.open("rb") as stream:
            payload = stream.read(limit + 1)
        if len(payload) > limit:
            return 413, {"error": "Input JSON exceeds 16 MiB"}
        entries = json.loads(payload)
    except OSError:
        return 404, {"error": "JSON file is unavailable"}
    except (ValueError, RecursionError):
        return 400, {"error": "Unable to parse input JSON"}
    if (
        not isinstance(entries, list)
        or not entries
        or not all(
            isinstance(entry, dict) and isinstance(entry.get("sequences"), list)
            for entry in entries
        )
    ):
        return 400, {"error": "Expected a nonempty array of entries with sequences"}
    for entry in entries:
        map_path = entry.get("map_path")
        if isinstance(map_path, str) and map_path.strip():
            entry["map_path"] = _resolve_input_map_path(map_path, path)
    return 200, {"name": path.name, "entries": entries}


def resolve_server_map(
    raw_path: Any, uploads_dir: Path
) -> tuple[int, dict[str, Any], tuple[str, dict[str, Any]] | None]:
    """Validate a server map path inside allowed roots and issue a scoped preview ID."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return 400, {"error": "Map path is required"}, None
    cleaned = raw_path.strip()
    if _has_traversal_components(cleaned):
        return 400, {"error": "Invalid map path"}, None

    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        if candidate.parts and candidate.parts[0] == "assets":
            candidate = resolve_asset_path(candidate)
        else:
            return 403, {"error": "Path is outside configured map directories"}, None

    try:
        resolved = candidate.resolve(strict=True)
        st = resolved.stat()
    except OSError:
        return 404, {"error": "Map file not found"}, None

    roots = get_allowed_map_roots(uploads_dir)
    if _find_containing_root(resolved, roots) is None:
        return 403, {"error": "Path is outside configured map directories"}, None
    if not stat.S_ISREG(st.st_mode):
        return 400, {"error": "Map path must be a regular file"}, None
    if match_allowed_map_extension(resolved.name) is None:
        return (
            400,
            {
                "error": (
                    "Unsupported map format; expected .mrc, .map, or .ccp4 "
                    "(optionally .gz)"
                )
            },
            None,
        )

    map_id = _make_artifact_id("m", f"preview\0{resolved}")
    download_name = resolved.name
    if download_name.lower().endswith(".gz"):
        download_name = download_name[:-3]
    manifest_entry = {
        "kind": "preview_density",
        "ext": "ccp4",
        "path": str(resolved),
        "download_name": download_name,
    }
    payload = {
        "map_path": str(resolved),
        "density": {
            "label": resolved.name,
            "url": f"/api/maps/file/{map_id}.ccp4",
            "format": "ccp4",
            "is_binary": True,
        },
    }
    return 200, payload, (map_id, manifest_entry)


def serve_preview_map(
    handler: Any,
    uploads_dir: Path,
    preview_entry: dict[str, Any] | None,
    map_id: str,
) -> None:
    """Serve a previously resolved server map by its opaque scoped ID."""
    if not isinstance(preview_entry, dict):
        handler._respond(404, error="Unknown map preview")
        return
    raw_path = preview_entry.get("path")
    if not isinstance(raw_path, str):
        handler._respond(404, error="Map file not found")
        return
    target = _resolve_regular_file(Path(raw_path))
    if target is None or match_allowed_map_extension(target.name) is None:
        handler._respond(404, error="Map file not found")
        return
    roots = get_allowed_map_roots(uploads_dir)
    if _find_containing_root(target, roots) is None:
        handler._respond(404, error="Map file not found")
        return
    download_name = _safe_header_filename(
        str(preview_entry.get("download_name") or f"{map_id}.ccp4"),
        f"{map_id}.ccp4",
    )
    _serve_density_file(handler, target, download_name, fallback_id=map_id)


def _read_exact(stream: Any, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        piece = stream.read(size - len(buf))
        if not piece:
            break
        buf.extend(piece)
    return bytes(buf)


def _stream_chunked_upload(
    rfile: Any, out: Any, limit: int
) -> tuple[int, str | None, int | None]:
    """Read HTTP/1.1 chunked request body into out with strict size bound.

    Returns (bytes_written, error_message, http_status) where error_message is None on success.
    """
    written = 0
    while True:
        size_line = rfile.readline(64 * 1024)
        if not size_line or not size_line.endswith(b"\n"):
            return written, "Incomplete chunked map upload", 400
        size_token = size_line.split(b";", 1)[0].strip()
        try:
            chunk_size = int(size_token, 16)
        except ValueError:
            return written, "Invalid chunked upload encoding", 400
        if chunk_size < 0:
            return written, "Invalid chunked upload encoding", 400
        if chunk_size == 0:
            # Consume trailing headers up to the terminating CRLF.
            while True:
                trailer = rfile.readline(64 * 1024)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            return written, None, None
        if written + chunk_size > limit:
            return (
                written,
                f"Uploaded map exceeds maximum allowed size ({limit} bytes)",
                413,
            )
        remaining = chunk_size
        while remaining > 0:
            piece = rfile.read(min(STREAM_CHUNK_SIZE, remaining))
            if not piece:
                return written, "Incomplete chunked map upload", 400
            out.write(piece)
            written += len(piece)
            remaining -= len(piece)
        crlf = _read_exact(rfile, 2)
        if crlf != b"\r\n":
            return written, "Malformed chunked map upload", 400


def handle_map_upload(
    handler: Any,
    uploads_dir: Path,
    *,
    max_bytes: int | None = None,
) -> None:
    """Stream a raw binary map upload into a generated path inside uploads_dir."""
    limit = max_map_upload_bytes() if max_bytes is None else max_bytes
    safe_stem, ext = sanitize_upload_filename(
        handler.headers.get("X-CryoZeta-Filename")
    )

    raw_length = handler.headers.get("Content-Length")
    transfer_encoding = (handler.headers.get("Transfer-Encoding") or "").lower()
    is_chunked = "chunked" in transfer_encoding

    content_length: int | None = None
    if raw_length is not None:
        try:
            content_length = int(raw_length)
        except ValueError:
            handler.close_connection = True
            handler._respond(400, error="Invalid Content-Length header")
            return
        if content_length <= 0:
            handler._respond(400, error="Uploaded map is empty")
            return
        if content_length > limit:
            handler.close_connection = True
            handler._respond(
                413,
                error=f"Uploaded map exceeds maximum allowed size ({limit} bytes)",
            )
            return
    elif not is_chunked:
        handler.close_connection = True
        handler._respond(411, error="Content-Length header is required")
        return

    uploads_dir.mkdir(parents=True, exist_ok=True)
    uploads_root = uploads_dir.resolve(strict=True)
    upload_id = uuid4().hex[:12]
    tmp_path = uploads_root / f".upload-{upload_id}.part"
    final_path = uploads_root / f"{upload_id}-{safe_stem}{ext}"
    if not final_path.resolve().is_relative_to(uploads_root):
        raise ValueError("Invalid map upload destination")

    written = 0
    completed = False
    error_status: int | None = None
    error_message: str | None = None
    try:
        with tmp_path.open("wb") as out:
            if content_length is not None:
                remaining = content_length
                while remaining > 0:
                    chunk = handler.rfile.read(min(STREAM_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > limit:
                        error_status = 413
                        error_message = (
                            f"Uploaded map exceeds maximum allowed size ({limit} bytes)"
                        )
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
                if error_status is None and written != content_length:
                    error_status = 400
                    error_message = "Incomplete map upload"
            else:
                written, err_msg, err_status = _stream_chunked_upload(
                    handler.rfile, out, limit
                )
                if err_msg is not None:
                    error_status = err_status or 400
                    error_message = err_msg
                elif written <= 0:
                    error_status = 400
                    error_message = "Uploaded map is empty"
        if error_status is None:
            os.replace(tmp_path, final_path)
            completed = True
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True
        return
    finally:
        if not completed:
            tmp_path.unlink(missing_ok=True)

    if error_status is not None:
        handler.close_connection = True
        handler._respond(error_status, error=error_message or "Upload failed")
        return

    handler._respond(200, map_path=str(final_path))

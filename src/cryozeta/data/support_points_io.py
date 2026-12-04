"""Format and export support-point mmCIF without model dependencies."""

import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4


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

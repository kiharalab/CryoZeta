import os
from pathlib import Path
from typing import Any


def is_safe_entry_name(name: Any) -> bool:
    """Check that a job entry name is a single filesystem component."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and name not in {".", ".."}
        and not any(ch in "/\\" or ord(ch) < 32 for ch in name)
    )


def validate_entry_names(entries: Any) -> list[str]:
    """Validate the job entry list and return its distinct names in input order."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("Input JSON must contain a non-empty list of entries")
    names = []
    seen = set()
    for index, item in enumerate(entries, 1):
        name = item.get("name") if isinstance(item, dict) else None
        if not is_safe_entry_name(name):
            raise ValueError(f"Entry {index} needs a safe, non-empty name")
        if name in seen:
            raise ValueError(f"Duplicate entry name: {name!r}")
        names.append(name)
        seen.add(name)
    return names


def resolve_entry_dir(root: str | Path, name: str, *parts: str) -> Path:
    """Resolve an entry subdirectory and reject symlink redirection."""
    if not is_safe_entry_name(name):
        raise ValueError("Invalid entry name")
    path = Path(root).expanduser().resolve().joinpath(name, *parts)
    if path.resolve() != path:
        raise ValueError(f"Entry path is redirected by a symbolic link: {path}")
    return path


def get_repo_root() -> Path:
    """Return the CryoZeta repository root for source/editable installs."""
    return Path(__file__).resolve().parent.parent.parent.parent


def get_assets_dir() -> Path:
    """Return the preferred assets directory for runtime data files."""
    assets_dir = os.getenv("CRYOZETA_ASSETS_DIR")
    if assets_dir:
        return Path(assets_dir).expanduser().resolve()

    project_root = os.getenv("PIXI_PROJECT_ROOT")
    if project_root:
        return (Path(project_root).expanduser().resolve() / "assets").resolve()

    return get_repo_root() / "assets"


def resolve_asset_path(path: str | Path) -> Path:
    """Resolve a CryoZeta asset path independently of the current directory."""
    asset_path = Path(path).expanduser()
    if asset_path.is_absolute():
        return asset_path.resolve()

    parts = asset_path.parts
    if parts and parts[0] == "assets":
        asset_path = Path(*parts[1:])

    return (get_assets_dir() / asset_path).resolve()

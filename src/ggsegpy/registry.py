from __future__ import annotations

import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen, urlretrieve

if TYPE_CHECKING:
    from ggsegpy.atlas import BrainAtlas

REGISTRY_URL = (
    "https://api.github.com/repos/ggsegverse/ggsegpy-data/contents/registry.json"
)
CACHE_DIR = (
    Path(os.environ.get("GGSEGPY_CACHE") or Path.home() / ".cache" / "ggsegpy")
    .expanduser()
    .resolve()
)


def list_atlases(refresh: bool = False) -> dict[str, dict]:
    """List available atlases from the ggsegpy-data registry."""
    registry = _fetch_registry(refresh=refresh)
    return {
        name: {
            "version": info["version"],
            "title": info.get("title", name),
            "description": info.get("description", ""),
            "exported": info.get("exported", False),
            "n_files": len(info.get("files", [])),
        }
        for name, info in registry.items()
    }


def fetch_atlas(name: str, force: bool = False) -> BrainAtlas | dict[str, BrainAtlas]:
    """Fetch an atlas package from the ggsegpy-data registry.

    Files are cached under ``~/.cache/ggsegpy`` (or ``$GGSEGPY_CACHE``) and
    reused offline; see the "Offline atlases" guide.

    Args:
        name: Atlas package name (e.g., 'ggsegDKT', 'ggsegSchaefer')
        force: Re-download even if cached

    Returns:
        The package's atlas, or a dict keyed by atlas name when the package
        ships several (e.g. ggsegSchaefer).
    """
    registry = _fetch_registry()

    if name not in registry:
        available = [k for k, v in registry.items() if v.get("exported")]
        raise ValueError(
            f"Atlas '{name}' not found. Available: {', '.join(sorted(available))}"
        )

    info = registry[name]
    if not info.get("exported"):
        raise ValueError(f"Atlas '{name}' has not been exported yet")

    atlas_dir = CACHE_DIR / _safe_name(name) / f"v{_safe_name(info['version'])}"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    for file_info in info.get("files", []):
        _check_file_entry(file_info)
        file_path = atlas_dir / file_info["name"]
        if (
            force
            or not file_path.exists()
            or not _verify_sha256(file_path, file_info["sha256"])
        ):
            _download_file(file_info["url"], file_path, file_info["sha256"])

    return _load_atlas_from_cache(atlas_dir, info)


def _safe_name(name: str) -> str:
    """Refuse registry-supplied names that would escape the cache directory."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Unsafe registry file name: {name!r}")
    return name


def _check_file_entry(file_info: dict) -> None:
    _safe_name(file_info.get("name", ""))
    if not file_info.get("sha256"):
        raise ValueError(f"Registry entry {file_info.get('name')!r} has no sha256")
    if not str(file_info.get("url", "")).startswith("https://"):
        raise ValueError(f"Registry URL for {file_info['name']!r} is not https")


def _fetch_registry(refresh: bool = False) -> dict:
    cache_path = CACHE_DIR / "registry.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if not refresh and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < 24:
            with open(cache_path) as f:
                return json.load(f)

    try:
        import base64

        with urlopen(REGISTRY_URL, timeout=10) as response:
            api_response = json.loads(response.read().decode())
            content = base64.b64decode(api_response["content"]).decode()
            data = json.loads(content)
            with open(cache_path, "w") as f:
                json.dump(data, f)
            return data
    except Exception:
        if cache_path.exists():
            with open(cache_path) as f:
                return json.load(f)
        raise


def _download_file(url: str, path: Path, expected_sha256: str):
    print(f"Downloading {path.name}...")
    urlretrieve(url, path)

    if not _verify_sha256(path, expected_sha256):
        path.unlink()
        raise ValueError(f"SHA256 mismatch for {path.name}")


def _verify_sha256(path: Path, expected: str | None) -> bool:
    if not expected or not path.exists():
        return False
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest() == expected


def _load_atlas_from_cache(
    atlas_dir: Path, info: dict
) -> BrainAtlas | dict[str, BrainAtlas]:
    from ggsegpy.atlases import UnsupportedAtlasType, load_atlas

    names = [
        f["name"].removesuffix("_meta.json")
        for f in info.get("files", [])
        if f["name"].endswith("_meta.json")
    ]
    if not names:
        raise ValueError(
            f"No *_meta.json among the files in {atlas_dir}: this export predates "
            "the format this ggsegpy reads. It is refreshed when the atlas package "
            "next releases; until then use an older ggsegpy."
        )
    atlases = {}
    for name in names:
        try:
            atlases[name] = load_atlas(name, atlas_dir)
        except UnsupportedAtlasType as unsupported:
            warnings.warn(f"Skipping {name}: {unsupported}", stacklevel=3)
    if not atlases:
        raise ValueError(f"No atlas in {atlas_dir} has a type ggsegpy can draw")
    if len(atlases) == 1:
        return next(iter(atlases.values()))
    return atlases


def clear_cache(name: str | None = None):
    """Clear cached atlas data.

    Args:
        name: Specific atlas to clear, or None to clear all
    """
    if name:
        atlas_dir = CACHE_DIR / _safe_name(name)
        if atlas_dir.exists():
            import shutil

            shutil.rmtree(atlas_dir)
    else:
        if CACHE_DIR.exists():
            import shutil

            shutil.rmtree(CACHE_DIR)


__all__ = ["list_atlases", "fetch_atlas", "clear_cache"]

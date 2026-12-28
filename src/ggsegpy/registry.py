from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.request import urlopen, urlretrieve

if TYPE_CHECKING:
    from ggsegpy.atlas import BrainAtlas

REGISTRY_URL = (
    "https://api.github.com/repos/ggsegverse/ggsegpy-data/contents/registry.json"
)
CACHE_DIR = Path.home() / ".cache" / "ggsegpy"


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


def fetch_atlas(name: str, force: bool = False) -> BrainAtlas:
    """Fetch an atlas from ggsegpy-data and return as a BrainAtlas object.

    Args:
        name: Atlas package name (e.g., 'ggsegDKT', 'ggsegSchaefer')
        force: Re-download even if cached

    Returns:
        BrainAtlas object with core, 2D, and 3D data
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

    atlas_dir = CACHE_DIR / name / f"v{info['version']}"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    for file_info in info.get("files", []):
        file_path = atlas_dir / file_info["name"]
        if (
            force
            or not file_path.exists()
            or not _verify_sha256(file_path, file_info.get("sha256"))
        ):
            _download_file(file_info["url"], file_path, file_info.get("sha256"))

    return _load_atlas_from_cache(atlas_dir, info)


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


def _download_file(url: str, path: Path, expected_sha256: str | None = None):
    print(f"Downloading {path.name}...")
    urlretrieve(url, path)

    if expected_sha256 and not _verify_sha256(path, expected_sha256):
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
    from ggsegpy.atlases import load_atlas

    names = [
        f["name"].removesuffix("_meta.json")
        for f in info.get("files", [])
        if f["name"].endswith("_meta.json")
    ]
    atlases = {name: load_atlas(name, atlas_dir) for name in names}
    if len(atlases) == 1:
        return next(iter(atlases.values()))
    return atlases


def clear_cache(name: str | None = None):
    """Clear cached atlas data.

    Args:
        name: Specific atlas to clear, or None to clear all
    """
    if name:
        atlas_dir = CACHE_DIR / name
        if atlas_dir.exists():
            import shutil

            shutil.rmtree(atlas_dir)
    else:
        if CACHE_DIR.exists():
            import shutil

            shutil.rmtree(CACHE_DIR)


__all__ = ["list_atlases", "fetch_atlas", "clear_cache"]

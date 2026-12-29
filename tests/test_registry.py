from __future__ import annotations

from pathlib import Path

import pytest

from ggsegpy.registry import (
    _check_file_entry,
    _load_atlas_from_cache,
    _safe_name,
    clear_cache,
)


class TestSafeName:
    @pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/b", "", "..", "."])
    def test_rejects_names_that_escape_the_cache(self, name):
        with pytest.raises(ValueError, match="Unsafe"):
            _safe_name(name)

    def test_accepts_plain_file_names(self):
        assert _safe_name("dk_core.parquet") == "dk_core.parquet"

    def test_clear_cache_rejects_traversal(self):
        with pytest.raises(ValueError, match="Unsafe"):
            clear_cache("..")


class TestCheckFileEntry:
    def test_requires_sha256(self):
        with pytest.raises(ValueError, match="sha256"):
            _check_file_entry({"name": "a.parquet", "url": "https://x/a"})

    def test_requires_https(self):
        with pytest.raises(ValueError, match="https"):
            _check_file_entry({"name": "a.parquet", "url": "http://x/a", "sha256": "0"})

    def test_accepts_complete_entry(self):
        _check_file_entry({"name": "a.parquet", "url": "https://x/a", "sha256": "0"})


class TestLoadAtlasFromCache:
    def test_export_without_meta_raises(self, tmp_path):
        info = {"files": [{"name": "dk_core.parquet"}, {"name": "dk_2d.parquet"}]}
        with pytest.raises(ValueError, match="predates"):
            _load_atlas_from_cache(tmp_path, info)

    def test_unsupported_sub_atlas_is_skipped_with_warning(self, tmp_path):
        from tests.test_atlases import copy_atlas_files

        copy_atlas_files("dk", tmp_path, "ok")
        copy_atlas_files("dk", tmp_path, "cb", atlas_type="spinal")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        with pytest.warns(UserWarning, match="Skipping cb"):
            atlas = _load_atlas_from_cache(tmp_path, info)
        assert atlas.atlas == "dk"

    def test_data_errors_are_not_swallowed(self, tmp_path):
        import numpy as np
        import pandas as pd

        from tests.test_atlases import copy_atlas_files

        copy_atlas_files("tracula", tmp_path, "t")
        df = pd.read_parquet(tmp_path / "t_3d.parquet")
        df.at[0, "centerline"] = np.arange(7.0)
        df.to_parquet(tmp_path / "t_3d.parquet")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        with pytest.raises(ValueError, match="n x 3"):
            _load_atlas_from_cache(tmp_path, info)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("{tmp}", "{tmp}"),
        ("~/ggsegpy-cache", str(Path.home() / "ggsegpy-cache")),
        ("", str(Path.home() / ".cache" / "ggsegpy")),
    ],
)
def test_cache_dir_honours_env_var(monkeypatch, tmp_path, value, expected):
    import importlib

    import ggsegpy.registry as registry

    monkeypatch.setenv("GGSEGPY_CACHE", value.format(tmp=tmp_path))
    try:
        cache_dir = importlib.reload(registry).CACHE_DIR
    finally:
        monkeypatch.delenv("GGSEGPY_CACHE")
        importlib.reload(registry)
    assert cache_dir == Path(expected.format(tmp=tmp_path)).resolve()

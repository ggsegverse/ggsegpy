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
    def test_export_without_parquet_raises(self, tmp_path):
        info = {"files": [{"name": "dk_meta.json"}]}
        with pytest.raises(ValueError, match="No atlas parquet"):
            _load_atlas_from_cache(tmp_path, info)

    def test_old_format_export_raises_naming_each_file(self, tmp_path):
        import pandas as pd

        pd.DataFrame({"label": ["x"]}).to_parquet(tmp_path / "dk_core.parquet")
        info = {"files": [{"name": "dk_core.parquet"}]}
        with pytest.warns(UserWarning, match="Skipping dk_core"):
            with pytest.raises(ValueError, match="dk_core: .*no ggseg metadata"):
                _load_atlas_from_cache(tmp_path, info)

    def test_stray_parquet_beside_an_atlas_is_skipped(self, tmp_path):
        import pandas as pd

        from tests.test_atlases import copy_atlas_files

        copy_atlas_files("dk", tmp_path, "dk")
        pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "notes.parquet")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        with pytest.warns(UserWarning, match="Skipping notes"):
            atlas = _load_atlas_from_cache(tmp_path, info)
        assert atlas.atlas == "dk"

    def test_unsupported_sub_atlas_is_skipped_with_warning(self, tmp_path):
        from tests.test_atlases import copy_atlas_files

        copy_atlas_files("dk", tmp_path, "ok")
        copy_atlas_files("dk", tmp_path, "cb", atlas_type="spinal")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        with pytest.warns(UserWarning, match="Skipping cb"):
            atlas = _load_atlas_from_cache(tmp_path, info)
        assert atlas.atlas == "dk"

    def test_data_errors_are_not_swallowed(self, tmp_path):
        from tests.test_atlases import copy_atlas_files

        copy_atlas_files("dk", tmp_path, "broken", drop=("context",))
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        with pytest.raises(ValueError, match="missing the column"):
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

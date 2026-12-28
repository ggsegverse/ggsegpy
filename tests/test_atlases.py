from __future__ import annotations

import json
import shutil

import pytest

from ggsegpy import SubcorticalAtlas, atlas_display, dk
from ggsegpy.atlases import DATA_DIR, load_atlas
from ggsegpy.registry import _load_atlas_from_cache


def copy_atlas_files(src_name, dst_dir, dst_name, atlas_type=None):
    for suffix in ("core.parquet", "2d.parquet", "3d.parquet", "meta.json"):
        shutil.copy(DATA_DIR / f"{src_name}_{suffix}", dst_dir / f"{dst_name}_{suffix}")
    if atlas_type:
        meta_path = dst_dir / f"{dst_name}_meta.json"
        meta = json.loads(meta_path.read_text())
        meta["type"] = atlas_type
        meta_path.write_text(json.dumps(meta))


class TestLoadAtlas:
    def test_region_is_short_key_and_display_is_long_name(self):
        atlas = dk()
        row = atlas.core[atlas.core["label"] == "lh_bankssts"].iloc[0]
        assert row["region"] == "bankssts"
        assert row["display"] == "banks of superior temporal sulcus"
        assert atlas_display(atlas)[0] == "banks of superior temporal sulcus"

    def test_context_geometry_has_no_core_row(self):
        atlas = dk()
        assert "lh_unknown" not in atlas.core["label"].values
        context = atlas.data.ggseg[atlas.data.ggseg["label"] == "lh_unknown"]
        assert len(context) > 0
        assert (context["hemi"] == "left").all()
        assert (context["color"] == "#A9A9A9").all()

    def test_subcortical_faces_are_zero_based_ints(self):
        atlas = load_atlas("aseg", DATA_DIR)
        faces = atlas.data.ggseg3d.iloc[0]["faces"]
        assert min(min(f) for f in faces) == 0
        assert all(isinstance(v, int) for v in faces[0])

    def test_white_matter_loads_as_subcortical(self, tmp_path):
        copy_atlas_files("aseg", tmp_path, "wm", atlas_type="white_matter")
        atlas = load_atlas("wm", tmp_path)
        assert isinstance(atlas, SubcorticalAtlas)
        assert atlas.type == "white_matter"

    def test_unsupported_type_raises(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "cb", atlas_type="cerebellar")
        with pytest.raises(ValueError, match="cerebellar"):
            load_atlas("cb", tmp_path)


class TestLoadAtlasFromCache:
    def test_single_atlas_returns_atlas(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "dk")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        atlas = _load_atlas_from_cache(tmp_path, info)
        assert atlas.atlas == "dk"
        assert atlas.data.mesh is not None

    def test_multiple_atlases_return_dict(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "a")
        copy_atlas_files("dk", tmp_path, "b")
        info = {"files": [{"name": p.name} for p in tmp_path.iterdir()]}
        atlases = _load_atlas_from_cache(tmp_path, info)
        assert set(atlases) == {"a", "b"}

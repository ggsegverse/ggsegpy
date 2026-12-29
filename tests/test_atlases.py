from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from plotnine import ggplot

from ggsegpy import (
    SubcorticalAtlas,
    add_atlas,
    annotate_brain,
    aseg,
    atlas_display,
    dk,
    geom_brain,
    ggseg3d,
    hippunfold,
    suit,
    tracula,
)
from ggsegpy.atlases import DATA_DIR, load_atlas
from ggsegpy.registry import _load_atlas_from_cache


def copy_atlas_files(src_name, dst_dir, dst_name, atlas_type=None, skip=()):
    for suffix in ("core.parquet", "2d.parquet", "3d.parquet", "meta.json"):
        if suffix in skip:
            continue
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
        assert (context["region"] == "unknown").all()
        assert (context["color"] == "#A9A9A9").all()

    def test_unprefixed_context_is_midline(self):
        context = aseg().data.ggseg.query("label == 'cortex'")
        assert len(context) > 0
        assert (context["hemi"] == "midline").all()

    def test_centerlines_are_read_column_major(self):
        raw = pd.read_parquet(DATA_DIR / "tracula_3d.parquet").iloc[0]["centerline"]
        n = len(raw) // 3
        first_point = tracula().data.ggseg3d.iloc[0]["centerline"][0]
        assert first_point == [raw[0], raw[n], raw[2 * n]]

    def test_ragged_centerline_names_the_label(self, tmp_path):
        copy_atlas_files("tracula", tmp_path, "t")
        df = pd.read_parquet(tmp_path / "t_3d.parquet")
        df.at[0, "centerline"] = np.arange(7.0)
        df.to_parquet(tmp_path / "t_3d.parquet")
        with pytest.raises(ValueError, match=df.at[0, "label"]):
            load_atlas("t", tmp_path)

    def test_2d_only_atlas_loads_and_refuses_3d(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "flat", skip=("3d.parquet",))
        atlas = load_atlas("flat", tmp_path)
        assert atlas.data.ggseg3d is None
        assert isinstance(ggplot() + geom_brain(atlas=atlas), ggplot)
        with pytest.raises(ValueError, match="no 3D"):
            ggseg3d(atlas=atlas)
        with pytest.raises(ValueError, match="no 3D"):
            add_atlas(ggseg3d(atlas=dk()), atlas=atlas)

    def test_3d_only_atlas_loads_and_refuses_2d(self, tmp_path):
        copy_atlas_files("aseg", tmp_path, "solid", skip=("2d.parquet",))
        atlas = load_atlas("solid", tmp_path)
        assert atlas.data.ggseg is None
        assert len(ggseg3d(atlas=atlas).data) > 0
        data = pd.DataFrame({"label": ["Left-Thalamus"], "value": [1.0]})
        assert len(ggseg3d(data=data, atlas=atlas, color="value").data) > 0
        with pytest.raises(ValueError, match="no 2D"):
            geom_brain(atlas=atlas).layers
        with pytest.raises(ValueError, match="no 2D"):
            annotate_brain(atlas=atlas)

    def test_core_without_color_gets_default_palette(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "plain")
        core = pd.read_parquet(tmp_path / "plain_core.parquet").drop(columns="color")
        core.to_parquet(tmp_path / "plain_core.parquet")
        atlas = load_atlas("plain", tmp_path)
        assert set(atlas.palette.values()) == {"#A9A9A9"}

    def test_atlas_display_falls_back_to_region(self):
        atlas = dk()
        atlas.core = atlas.core.drop(columns="display")
        assert atlas_display(atlas) == atlas.core["region"].tolist()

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
        copy_atlas_files("dk", tmp_path, "cb", atlas_type="spinal")
        with pytest.raises(ValueError, match="spinal"):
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


class TestFlatmapAtlases:
    @pytest.mark.parametrize("accessor", [suit, hippunfold])
    def test_loads_and_draws_in_2d_only(self, accessor):
        atlas = accessor()
        assert atlas.type in ("cerebellar", "hippocampal")
        assert atlas.data.ggseg3d is None
        assert isinstance(ggplot() + geom_brain(atlas=atlas), ggplot)
        with pytest.raises(ValueError, match="no 3D"):
            ggseg3d(atlas=atlas)

    def test_bundled_set_matches_ggseg_formats(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "check_atlas_drift", DATA_DIR.parents[3] / "scripts/check_atlas_drift.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.drift(DATA_DIR) == []
        assert module.drift(DATA_DIR, DATA_DIR.parent) != []

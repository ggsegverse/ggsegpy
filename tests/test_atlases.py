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
    def test_draws_in_2d(self, accessor):
        assert isinstance(ggplot() + geom_brain(atlas=accessor()), ggplot)

    def test_suit_draws_surface_and_nuclei_on_the_suit_mesh(self):
        atlas = suit()
        mesh = atlas.data.mesh.get("suit").whole
        n_vertices = len(mesh.vertices)
        assert all(
            0 <= min(v) and max(v) < n_vertices
            for v in atlas.data.ggseg3d["vertex_indices"]
        )
        assert int(mesh.faces.min().min()) == 0
        fig = ggseg3d(atlas=atlas, palette={"left_I_IV": "#FF0000"})
        surface, *nuclei = fig.data
        assert surface.name == "cerebellum" and surface.opacity == 0.3
        assert "#FF0000" in surface.vertexcolor
        assert len(nuclei) == len(atlas.data.nuclei)
        first = atlas.data.nuclei.set_index("label").loc[nuclei[0].name, "vertices"]
        assert list(nuclei[0].x) == [v[0] for v in first]

    def test_suit_without_nuclei_in_view_is_opaque(self):
        fig = ggseg3d(atlas=suit(), hemisphere="midline")
        assert len(fig.data) == 1 and fig.data[0].opacity == 1.0

    def test_hippunfold_draws_each_hemisphere_mesh_at_its_mni_position(self):
        atlas = hippunfold()
        hipp = atlas.data.mesh.get("hippunfold")
        for hemi, mesh in (("left", hipp.lh), ("right", hipp.rh)):
            labels = atlas.core.loc[atlas.core["hemi"] == hemi, "label"]
            indices = atlas.data.ggseg3d.set_index("label").loc[
                labels, "vertex_indices"
            ]
            assert indices.map(max).max() < len(mesh.vertices)
        fig = ggseg3d(atlas=atlas, palette={"left_CA1": "#FF0000"})
        assert [t.name for t in fig.data] == ["left hemisphere", "right hemisphere"]
        assert list(fig.data[0].x) == hipp.lh.vertices["x"].tolist()
        assert list(fig.data[1].x) == hipp.rh.vertices["x"].tolist()
        assert "#FF0000" in fig.data[0].vertexcolor
        assert "#FF0000" not in fig.data[1].vertexcolor

    def test_cortical_hemispheres_are_coloured_separately(self):
        fig = ggseg3d(atlas=dk(), palette={"lh_bankssts": "#FF0000"})
        assert "#FF0000" in fig.data[0].vertexcolor
        assert "#FF0000" not in fig.data[1].vertexcolor

    def test_whole_only_surface_is_refused_for_hemisphere_atlases(self):
        from ggsegpy import add_glassbrain

        with pytest.raises(ValueError, match="no per-hemisphere mesh"):
            ggseg3d(atlas=dk(), surface="suit")
        with pytest.raises(ValueError, match="no per-hemisphere mesh"):
            add_glassbrain(ggseg3d(atlas=dk()), surface="suit")

    def test_region_and_view_verbs_keep_the_nuclei_table(self):
        from ggsegpy import atlas_region_remove, atlas_view_keep

        pruned = atlas_region_remove(suit(), "Dentate")
        assert "left_Dentate" not in set(pruned.data.nuclei["label"])
        assert len(ggseg3d(atlas=pruned).data) == 1 + len(pruned.data.nuclei)
        flat = atlas_view_keep(suit(), "flatmap")
        assert set(flat.data.ggseg["view"]) == {"flatmap"}
        assert len(flat.data.nuclei) == 6

    def test_predicates_and_data_class_checks(self):
        from ggsegpy import (
            CerebellarAtlas,
            CorticalData,
            HippocampalAtlas,
            is_cerebellar_atlas,
            is_hippocampal_atlas,
        )

        assert is_cerebellar_atlas(suit()) and not is_cerebellar_atlas(dk())
        assert is_hippocampal_atlas(hippunfold()) and not is_hippocampal_atlas(suit())
        with pytest.raises(TypeError, match="CerebellarData"):
            CerebellarAtlas(
                atlas="x",
                type="cerebellar",
                core=suit().core,
                data=CorticalData(ggseg=None, ggseg3d=None),
            )
        with pytest.raises(TypeError, match="CorticalData"):
            HippocampalAtlas(
                atlas="x", type="hippocampal", core=suit().core, data=suit().data
            )

    def test_bundled_meshes_cover_every_surface(self):
        meshes = dk().data.mesh
        assert set(meshes.available_surfaces) == {
            "inflated",
            "pial",
            "white",
            "semi_inflated",
            "suit",
            "hippunfold",
        }
        assert meshes.get("suit").lh is None and meshes.get("suit").whole is not None

    def test_drift_check_reports_missing_extra_and_changed_files(self, tmp_path):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "check_atlas_drift", DATA_DIR.parents[3] / "scripts/check_atlas_drift.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        fresh = tmp_path / "fresh"
        shutil.copytree(DATA_DIR, fresh)
        assert module.drift(fresh, DATA_DIR) == []

        (fresh / "dk_meta.json").write_text('{"atlas": "dk", "type": "tract"}')
        (fresh / "suit_nuclei.parquet").unlink()
        (fresh / "extra_core.parquet").write_bytes(
            (DATA_DIR / "dk_core.parquet").read_bytes()
        )
        (fresh / ".DS_Store").write_bytes(b"")
        assert module.drift(fresh, DATA_DIR) == [
            "dk_meta.json: content differs",
            "extra_core.parquet: ggseg.formats ships it, ggsegpy does not",
            "suit_nuclei.parquet: ggsegpy ships it, ggseg.formats does not",
        ]

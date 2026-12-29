from __future__ import annotations

import shutil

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


def copy_atlas_files(src_name, dst_dir, dst_name, atlas_type=None, drop=()):
    """Copy a bundled atlas file, optionally retyping it or dropping columns."""
    import pyarrow.parquet as pq

    table = pq.read_table(DATA_DIR / f"{src_name}.parquet")
    table = table.drop_columns([c for c in drop if c in table.column_names])
    if atlas_type:
        metadata = dict(table.schema.metadata)
        metadata[b"ggseg.type"] = atlas_type.encode()
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, dst_dir / f"{dst_name}.parquet")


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

    def test_centerlines_are_point_lists(self):
        import pyarrow.parquet as pq

        table = pq.read_table(DATA_DIR / "tracula.parquet")
        label = table.column("label")[0].as_py()
        first = table.column("centerline")[0].as_py()[0]
        tangent = table.column("tangents")[0].as_py()[0]
        line = tracula().data.ggseg3d.set_index("label")
        assert line.loc[label, "centerline"][0] == [first["x"], first["y"], first["z"]]
        assert line.loc[label, "tangents"][0] == [
            tangent["x"],
            tangent["y"],
            tangent["z"],
        ]

    def test_centerlines_without_tangents_load(self, tmp_path):
        copy_atlas_files("tracula", tmp_path, "t", drop=("tangents",))
        ggseg3d_df = load_atlas("t", tmp_path).data.ggseg3d
        assert ggseg3d_df["tangents"].isna().all()
        assert ggseg3d_df["centerline"].map(len).gt(0).all()

    def test_2d_only_atlas_loads_and_refuses_3d(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "flat", drop=("vertex_indices",))
        atlas = load_atlas("flat", tmp_path)
        assert atlas.data.ggseg3d is None
        assert isinstance(ggplot() + geom_brain(atlas=atlas), ggplot)
        with pytest.raises(ValueError, match="no 3D"):
            ggseg3d(atlas=atlas)
        with pytest.raises(ValueError, match="no 3D"):
            add_atlas(ggseg3d(atlas=dk()), atlas=atlas)

    def test_3d_only_atlas_loads_and_refuses_2d(self, tmp_path):
        copy_atlas_files("aseg", tmp_path, "solid", drop=("geometry",))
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
        copy_atlas_files("dk", tmp_path, "plain", drop=("color",))
        atlas = load_atlas("plain", tmp_path)
        assert set(atlas.palette.values()) == {"#A9A9A9"}

    def test_atlas_display_falls_back_to_region(self):
        atlas = dk()
        atlas.core = atlas.core.drop(columns="display")
        assert atlas_display(atlas) == atlas.core["region"].tolist()

    def test_file_metadata_names_the_atlas_and_type(self):
        import pyarrow.parquet as pq

        metadata = pq.read_table(DATA_DIR / "suit.parquet").schema.metadata
        assert metadata[b"ggseg.atlas"] == b"suit"
        assert metadata[b"ggseg.type"] == b"cerebellar"
        assert metadata[b"ggseg.schema"] == b"1"

    def test_file_without_ggseg_metadata_is_refused(self, tmp_path):
        pd.DataFrame({"label": ["x"]}).to_parquet(tmp_path / "old.parquet")
        with pytest.raises(ValueError, match="no ggseg metadata"):
            load_atlas("old", tmp_path)

    def test_subcortical_faces_are_zero_based_ints(self):
        atlas = load_atlas("aseg", DATA_DIR)
        faces = atlas.data.ggseg3d.iloc[0]["faces"]
        assert min(min(f) for f in faces) == 0
        assert all(isinstance(v, int) for v in faces[0])

    def test_mesh_columns_keep_their_order(self):
        import pyarrow.parquet as pq

        table = pq.read_table(DATA_DIR / "aseg.parquet")
        label = table.column("label")[0].as_py()
        m = table.column("mesh")[0].as_py()
        row = aseg().data.ggseg3d.set_index("label").loc[label]
        assert row["vertices"][0] == [m["x"][0], m["y"][0], m["z"][0]]
        assert row["faces"][0] == [m["i"][0], m["j"][0], m["k"][0]]

    def test_bundled_files_carry_only_ggseg_metadata(self):
        import pyarrow.parquet as pq

        for path in DATA_DIR.glob("*.parquet"):
            keys = {k for k in (pq.read_table(path).schema.metadata or {})}
            assert all(k.startswith(b"ggseg.") for k in keys), path.name

    def test_schema_version_is_checked(self, tmp_path):
        import pyarrow.parquet as pq

        table = pq.read_table(DATA_DIR / "dk.parquet")
        metadata = dict(table.schema.metadata)
        metadata[b"ggseg.schema"] = b"2"
        pq.write_table(table.replace_schema_metadata(metadata), tmp_path / "v2.parquet")
        with pytest.raises(ValueError, match="schema '2'"):
            load_atlas("v2", tmp_path)

    def test_missing_required_column_is_named(self, tmp_path):
        copy_atlas_files("dk", tmp_path, "broken", drop=("context",))
        with pytest.raises(ValueError, match="context"):
            load_atlas("broken", tmp_path)

    def test_atlas_name_falls_back_to_the_file_name(self, tmp_path):
        import pyarrow.parquet as pq

        table = pq.read_table(DATA_DIR / "dk.parquet")
        pq.write_table(
            table.replace_schema_metadata(
                {b"ggseg.type": b"cortical", b"ggseg.schema": b"1"}
            ),
            tmp_path / "renamed.parquet",
        )
        assert load_atlas("renamed", tmp_path).atlas == "renamed"

    def test_all_null_nested_column_reads_as_absent(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(DATA_DIR / "dk.parquet")
        index = table.column_names.index("vertex_indices")
        nulls = pa.nulls(table.num_rows, pa.list_(pa.int32()))
        pq.write_table(
            table.set_column(index, "vertex_indices", nulls), tmp_path / "nv.parquet"
        )
        assert load_atlas("nv", tmp_path).data.ggseg3d is None

    @pytest.mark.parametrize(
        ("source", "column"), [("aseg", "mesh"), ("tracula", "centerline")]
    )
    def test_absent_3d_column_reads_as_absent(self, tmp_path, source, column):
        copy_atlas_files(source, tmp_path, "flat", drop=(column,))
        assert load_atlas("flat", tmp_path).data.ggseg3d is None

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

        copy_atlas_files("dk", fresh, "dk", atlas_type="tract")
        (fresh / "hippunfold.parquet").unlink()
        copy_atlas_files("dk", fresh, "extra")
        (fresh / ".DS_Store").write_bytes(b"")
        assert module.drift(fresh, DATA_DIR) == [
            "dk.parquet: content differs",
            "extra.parquet: ggseg.formats ships it, ggsegpy does not",
            "hippunfold.parquet: ggsegpy ships it, ggseg.formats does not",
        ]

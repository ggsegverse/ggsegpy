from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ggsegpy.atlas import (
    BrainAtlas,
    CerebellarAtlas,
    CorticalAtlas,
    HippocampalAtlas,
    SubcorticalAtlas,
    TractAtlas,
)
from ggsegpy.data import (
    BrainMeshes,
    CerebellarData,
    CorticalData,
    HemiMesh,
    SubcorticalData,
    SurfaceMesh,
    TractData,
)

DATA_DIR = Path(__file__).parent / "data"


class UnsupportedAtlasType(ValueError):
    pass


def dk() -> CorticalAtlas:
    return load_atlas("dk", DATA_DIR)


def aseg() -> SubcorticalAtlas:
    return load_atlas("aseg", DATA_DIR)


def tracula() -> TractAtlas:
    return load_atlas("tracula", DATA_DIR)


def suit() -> CerebellarAtlas:
    return load_atlas("suit", DATA_DIR)


def hippunfold() -> HippocampalAtlas:
    return load_atlas("hippunfold", DATA_DIR)


def load_atlas(name: str, data_dir: Path) -> BrainAtlas:
    """Build an atlas from the parquet tables ggsegpy-data's exporter writes.

    Expects ``{name}_core.parquet`` and ``{name}_meta.json`` in ``data_dir``;
    ``{name}_2d.parquet``, ``{name}_3d.parquet`` and, for a cerebellar atlas,
    ``{name}_nuclei.parquet`` are read when present, so an atlas may be
    2D-only or 3D-only.
    """
    with open(data_dir / f"{name}_meta.json") as f:
        meta = json.load(f)
    atlas_type = meta["type"]

    core = pd.read_parquet(data_dir / f"{name}_core.parquet")
    if "color" not in core.columns:
        core["color"] = "#A9A9A9"
    palette = dict(zip(core["label"], core["color"].fillna("#A9A9A9")))
    ggseg = _load_ggseg(data_dir / f"{name}_2d.parquet", core)
    path_3d = data_dir / f"{name}_3d.parquet"

    if atlas_type == "cortical":
        return CorticalAtlas(
            atlas=meta["atlas"],
            type=atlas_type,
            core=core,
            data=CorticalData(
                ggseg=ggseg,
                ggseg3d=pd.read_parquet(path_3d) if path_3d.exists() else None,
                mesh=_load_brain_meshes(),
            ),
            palette=palette,
        )
    if atlas_type in ("subcortical", "white_matter"):
        return SubcorticalAtlas(
            atlas=meta["atlas"],
            type=atlas_type,
            core=core,
            data=SubcorticalData(ggseg=ggseg, ggseg3d=_load_meshes(path_3d)),
            palette=palette,
        )
    if atlas_type == "tract":
        return TractAtlas(
            atlas=meta["atlas"],
            type=atlas_type,
            core=core,
            data=TractData(ggseg=ggseg, ggseg3d=_load_centerlines(path_3d)),
            palette=palette,
        )
    if atlas_type == "cerebellar":
        return CerebellarAtlas(
            atlas=meta["atlas"],
            type=atlas_type,
            core=core,
            data=CerebellarData(
                ggseg=ggseg,
                ggseg3d=pd.read_parquet(path_3d) if path_3d.exists() else None,
                mesh=_load_brain_meshes(),
                nuclei=_load_meshes(data_dir / f"{name}_nuclei.parquet"),
            ),
            palette=palette,
        )
    if atlas_type == "hippocampal":
        return HippocampalAtlas(
            atlas=meta["atlas"],
            type=atlas_type,
            core=core,
            data=CorticalData(
                ggseg=ggseg,
                ggseg3d=pd.read_parquet(path_3d) if path_3d.exists() else None,
                mesh=_load_brain_meshes(),
            ),
            palette=palette,
        )
    raise UnsupportedAtlasType(
        f"Atlas '{name}' has type '{atlas_type}', which ggsegpy cannot draw. "
        "Supported: cortical, subcortical, white_matter, tract, cerebellar, "
        "hippocampal."
    )


def _load_ggseg(path: Path, core: pd.DataFrame) -> gpd.GeoDataFrame | None:
    if not path.exists():
        return None
    from shapely import wkt

    df = pd.read_parquet(path)
    df["geometry"] = df["geometry_wkt"].apply(wkt.loads)
    df = df.drop(columns=["geometry_wkt"])
    df = df.merge(core, on="label", how="left")

    # Context geometry has no core row; infer its hemisphere from the label
    # prefix so hemi filtering keeps the medial wall, as ggseg does.
    context = df["hemi"].isna()
    labels = df.loc[context, "label"]
    inferred_hemi = pd.Series("midline", index=labels.index)
    inferred_hemi[labels.str.startswith("lh_")] = "left"
    inferred_hemi[labels.str.startswith("rh_")] = "right"
    df.loc[context, "hemi"] = inferred_hemi
    df.loc[context, "region"] = labels.str.replace(r"^[lr]h_", "", regex=True)
    df["color"] = df["color"].fillna("#A9A9A9")

    return gpd.GeoDataFrame(df, geometry="geometry")


def _load_brain_meshes() -> BrainMeshes | None:
    path = DATA_DIR / "brain_meshes.parquet"
    if not path.exists():
        return None

    df = pd.read_parquet(path)

    def make_hemi_mesh(row):
        verts = pd.DataFrame(
            {
                "x": np.array(row["vertices_x"]),
                "y": np.array(row["vertices_y"]),
                "z": np.array(row["vertices_z"]),
            }
        )
        faces = pd.DataFrame(
            {
                "i": np.array(row["faces_i"]),
                "j": np.array(row["faces_j"]),
                "k": np.array(row["faces_k"]),
            }
        )
        return HemiMesh(vertices=verts, faces=faces)

    surfaces = {name: SurfaceMesh() for name in df["surface"].unique()}
    for _, row in df.iterrows():
        slot = {"lh": "lh", "rh": "rh", "both": "whole"}[row["hemi"]]
        setattr(surfaces[row["surface"]], slot, make_hemi_mesh(row))

    return BrainMeshes(surfaces=surfaces)


def _load_meshes(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)

    def stack(row, cols):
        return np.column_stack([np.asarray(row[c]) for c in cols]).tolist()

    return pd.DataFrame(
        {
            "label": df["label"],
            "vertices": [
                stack(row, ["vertices_x", "vertices_y", "vertices_z"])
                for _, row in df.iterrows()
            ],
            "faces": [
                np.asarray(
                    stack(row, ["faces_i", "faces_j", "faces_k"]), dtype=int
                ).tolist()
                for _, row in df.iterrows()
            ],
        }
    )


def _load_centerlines(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)

    def reshape(label, arr):
        arr = np.asarray(arr)
        if arr.size % 3:
            raise ValueError(f"Centerline of {label!r} is not an n x 3 array")
        return arr.reshape(3, -1).T.tolist()

    df["centerline"] = [
        reshape(label, arr) for label, arr in zip(df["label"], df["centerline"])
    ]
    return df

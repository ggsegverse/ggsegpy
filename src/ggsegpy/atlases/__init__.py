from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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
NESTED_COLUMNS = ("geometry", "vertex_indices", "mesh", "centerline", "tangents")
SCHEMA_VERSION = "1"


class UnsupportedAtlasType(ValueError):
    pass


class NotAnAtlasFile(ValueError):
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
    """Build an atlas from ``{name}.parquet``, as ggsegpy-data's exporter writes it.

    One row per label with nested ``geometry``, ``vertex_indices``, ``mesh``
    and ``centerline`` columns, each null where the label has none, and the
    atlas name and type in the file metadata. An atlas may be 2D-only or
    3D-only.
    """
    table = pq.read_table(data_dir / f"{name}.parquet")
    meta = {
        key.decode()[len("ggseg.") :]: value.decode()
        for key, value in (table.schema.metadata or {}).items()
        if key.startswith(b"ggseg.")
    }
    if "type" not in meta:
        raise NotAnAtlasFile(
            f"{name}.parquet carries no ggseg metadata: either it is not an atlas "
            "or it predates the format this ggsegpy reads, which an atlas package "
            "refreshes when it next releases."
        )
    if meta.get("schema") != SCHEMA_VERSION:
        raise ValueError(
            f"{name}.parquet was built against atlas schema {meta.get('schema')!r}; "
            f"this ggsegpy reads schema {SCHEMA_VERSION}."
        )
    missing = {"label", "context"} - set(table.column_names)
    if missing:
        raise ValueError(f"{name}.parquet is missing the column(s) {sorted(missing)}")
    atlas_type = meta["type"]

    plain = [c for c in table.column_names if c not in NESTED_COLUMNS]
    rows = table.select(plain).to_pandas()
    core = rows[~rows["context"]].drop(columns="context").reset_index(drop=True)
    if "color" not in core.columns:
        core["color"] = "#A9A9A9"
    palette = dict(zip(core["label"], core["color"].fillna("#A9A9A9")))
    labels = rows["label"].tolist()

    ggseg = _geometry_frame(table, labels, core)
    vertices = _vertex_frame(table, labels)
    meshes = _mesh_frame(table, labels)
    centerlines = _centerline_frame(table, labels)
    common = dict(atlas=meta.get("atlas", name), type=atlas_type, core=core)

    if atlas_type == "cortical":
        data = CorticalData(ggseg=ggseg, ggseg3d=vertices, mesh=_load_brain_meshes())
        return CorticalAtlas(data=data, palette=palette, **common)
    if atlas_type in ("subcortical", "white_matter"):
        data = SubcorticalData(ggseg=ggseg, ggseg3d=meshes)
        return SubcorticalAtlas(data=data, palette=palette, **common)
    if atlas_type == "tract":
        data = TractData(ggseg=ggseg, ggseg3d=centerlines)
        return TractAtlas(data=data, palette=palette, **common)
    if atlas_type == "cerebellar":
        data = CerebellarData(
            ggseg=ggseg, ggseg3d=vertices, mesh=_load_brain_meshes(), nuclei=meshes
        )
        return CerebellarAtlas(data=data, palette=palette, **common)
    if atlas_type == "hippocampal":
        data = CorticalData(ggseg=ggseg, ggseg3d=vertices, mesh=_load_brain_meshes())
        return HippocampalAtlas(data=data, palette=palette, **common)
    raise UnsupportedAtlasType(
        f"Atlas '{name}' has type '{atlas_type}', which ggsegpy cannot draw. "
        "Supported: cortical, subcortical, white_matter, tract, cerebellar, "
        "hippocampal."
    )


def _column(table: pa.Table, name: str) -> list | None:
    return table.column(name).to_pylist() if name in table.column_names else None


def _geometry_frame(
    table: pa.Table, labels: list[str], core: pd.DataFrame
) -> gpd.GeoDataFrame | None:
    from shapely import from_wkb

    geometry = _column(table, "geometry")
    if geometry is None:
        return None
    records = [
        {"label": label, "view": piece["view"], "geometry": from_wkb(piece["wkb"])}
        for label, pieces in zip(labels, geometry)
        if pieces
        for piece in pieces
    ]
    if not records:
        return None
    df = pd.DataFrame(records).merge(core, on="label", how="left")

    # Context geometry has no core row; infer its hemisphere from the label
    # prefix so hemi filtering keeps the medial wall, as ggseg does.
    context = df["hemi"].isna()
    context_labels = df.loc[context, "label"]
    inferred_hemi = pd.Series("midline", index=context_labels.index)
    inferred_hemi[context_labels.str.startswith("lh_")] = "left"
    inferred_hemi[context_labels.str.startswith("rh_")] = "right"
    df.loc[context, "hemi"] = inferred_hemi
    df.loc[context, "region"] = context_labels.str.replace(r"^[lr]h_", "", regex=True)
    df["color"] = df["color"].fillna("#A9A9A9")

    return gpd.GeoDataFrame(df, geometry="geometry")


def _vertex_frame(table: pa.Table, labels: list[str]) -> pd.DataFrame | None:
    indices = _column(table, "vertex_indices")
    if indices is None:
        return None
    rows = [(label, np.asarray(v, dtype=int)) for label, v in zip(labels, indices) if v]
    return pd.DataFrame(rows, columns=["label", "vertex_indices"]) if rows else None


def _mesh_frame(table: pa.Table, labels: list[str]) -> pd.DataFrame | None:
    meshes = _column(table, "mesh")
    if meshes is None:
        return None
    rows = [
        (
            label,
            np.column_stack([m["x"], m["y"], m["z"]]).tolist(),
            np.column_stack([m["i"], m["j"], m["k"]]).astype(int).tolist(),
        )
        for label, m in zip(labels, meshes)
        if m and m["x"]
    ]
    return pd.DataFrame(rows, columns=["label", "vertices", "faces"]) if rows else None


def _centerline_frame(table: pa.Table, labels: list[str]) -> pd.DataFrame | None:
    centerlines = _column(table, "centerline")
    if centerlines is None:
        return None
    tangents = _column(table, "tangents") or [None] * len(labels)

    def points(pts):
        return [[p["x"], p["y"], p["z"]] for p in pts] if pts else None

    rows = [
        (label, points(line), points(tangent))
        for label, line, tangent in zip(labels, centerlines, tangents)
        if line
    ]
    columns = ["label", "centerline", "tangents"]
    return pd.DataFrame(rows, columns=columns) if rows else None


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

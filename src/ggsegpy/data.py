from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd


@dataclass
class HemiMesh:
    vertices: pd.DataFrame
    faces: pd.DataFrame


@dataclass
class SurfaceMesh:
    lh: HemiMesh | None = None
    rh: HemiMesh | None = None
    whole: HemiMesh | None = None


@dataclass
class BrainMeshes:
    surfaces: dict[str, SurfaceMesh]

    def get(self, surface: str = "inflated") -> SurfaceMesh | None:
        return self.surfaces.get(surface)

    @property
    def available_surfaces(self) -> list[str]:
        return list(self.surfaces.keys())


def _require_columns(df: pd.DataFrame | None, required: set[str], name: str) -> None:
    if df is not None and not required.issubset(df.columns):
        raise ValueError(
            f"{name} missing required columns: {required - set(df.columns)}"
        )


@dataclass
class CorticalData:
    ggseg: gpd.GeoDataFrame | None
    ggseg3d: pd.DataFrame | None
    mesh: BrainMeshes | None = None

    def __post_init__(self) -> None:
        _require_columns(self.ggseg, {"label", "hemi", "region", "geometry"}, "ggseg")
        _require_columns(self.ggseg3d, {"label", "vertex_indices"}, "ggseg3d")


@dataclass
class CerebellarData:
    ggseg: gpd.GeoDataFrame | None
    ggseg3d: pd.DataFrame | None
    mesh: BrainMeshes | None = None
    nuclei: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        _require_columns(self.ggseg, {"label", "hemi", "region", "geometry"}, "ggseg")
        _require_columns(self.ggseg3d, {"label", "vertex_indices"}, "ggseg3d")
        _require_columns(self.nuclei, {"label", "vertices", "faces"}, "nuclei")


@dataclass
class SubcorticalData:
    ggseg: gpd.GeoDataFrame | None
    ggseg3d: pd.DataFrame | None

    def __post_init__(self) -> None:
        _require_columns(self.ggseg3d, {"label", "vertices", "faces"}, "ggseg3d")


@dataclass
class TractData:
    ggseg: gpd.GeoDataFrame | None
    ggseg3d: pd.DataFrame | None

    def __post_init__(self) -> None:
        _require_columns(self.ggseg3d, {"label", "centerline"}, "ggseg3d")


AtlasData = CorticalData | CerebellarData | SubcorticalData | TractData

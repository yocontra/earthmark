"""Open multi-region transfer source catalog and preserved label loader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import geopandas
from shapely.validation import make_valid

if TYPE_CHECKING:
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

HE_AIM_FEATURESERVER: Final = (
    "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
    "HE_AIM_data/FeatureServer/0/query"
)


@dataclass(frozen=True, slots=True)
class TransferSource:
    """Metadata for an external multi-region transfer source."""

    key: str
    name: str
    region: str
    country: str
    license: str
    supervision: str
    source_url: str
    license_url: str
    attribution: str


TRANSFER_SOURCES: Final[dict[str, TransferSource]] = {
    "adaf_ireland": TransferSource(
        key="adaf_ireland",
        name="ADAF Ireland",
        region="ireland",
        country="Ireland",
        license="Apache-2.0",
        supervision="exact_masks",
        source_url="https://github.com/EarthObservation/adaf",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        attribution="EarthObservation ADAF contributors / Discovery Programme",
    ),
    "chactun_maya": TransferSource(
        key="chactun_maya",
        name="Chactun Maya",
        region="maya_lowlands",
        country="Mexico",
        license="CC BY 4.0",
        supervision="exact_masks",
        source_url="https://doi.org/10.6084/m9.figshare.22202395",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution="Chactun Lidar archaeological project (Figshare)",
    ),
    "historic_england_aim_uk": TransferSource(
        key="historic_england_aim_uk",
        name="Historic England AIM UK",
        region="united_kingdom",
        country="United Kingdom",
        license="OGL",
        supervision="public_external_weak",
        source_url=HE_AIM_FEATURESERVER,
        license_url=("https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"),
        attribution="Historic England (Open Government Licence v3.0)",
    ),
}


def load_preserved_southwest_labels(path: Path) -> geopandas.GeoDataFrame:
    """Load preserved Southwest label GeoJSON with clean, valid geometries.

    Missing and empty geometries are dropped; invalid geometries are repaired
    with ``shapely.validation.make_valid``. The source CRS is preserved, with
    EPSG:4326 assumed only when the file declares none.
    """
    gdf = geopandas.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    geometry_name = gdf.geometry.name
    gdf = gdf.loc[~gdf.geometry.isna()].copy()
    gdf = gdf.loc[~gdf.geometry.is_empty].reset_index(drop=True)
    if gdf.empty:
        return cast("geopandas.GeoDataFrame", gdf)
    repaired: list[BaseGeometry] = [
        geometry if geometry.is_valid else make_valid(geometry) for geometry in gdf.geometry
    ]
    repaired_series = geopandas.GeoSeries(repaired, index=gdf.index, crs=gdf.crs)
    keep = ~repaired_series.isna() & ~repaired_series.is_empty
    if not bool(keep.all()):
        gdf = gdf.loc[keep].reset_index(drop=True)
        repaired_series = repaired_series.loc[keep].reset_index(drop=True)
    gdf[geometry_name] = repaired_series
    return cast("geopandas.GeoDataFrame", gdf)

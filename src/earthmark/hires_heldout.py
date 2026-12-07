# ruff: file-ignore[blocking-path-method-in-async-function]
"""Deterministic held-out AOI selection from the public NRHP point layer.

The NRHP service provides points, not structure footprints. This module chooses
the AOIs and records every exclusion; a human still has to draw the filled
polygons inside each 2 km window. No feature is counted as annotated here.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import anyio
import httpx

from earthmark.geo import haversine_m
from earthmark.hires import aoi_bbox

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from earthmark.config import RegionConfig

NRHP_LAYER_URL: Final = (
    "https://mapservices.nps.gov/arcgis/rest/services/"
    "cultural_resources/nrhp_locations/MapServer/0/query"
)
WHERE: Final = "State='ARIZONA' AND ResType='site' AND NumCSite>0"
PAGE_SIZE: Final = 1000
MAX_RECORDS: Final = 20_000
CLUSTER_RADIUS_M: Final = 10_000.0
AOI_HALF_M: Final = 1000.0
EXCLUSION_RADIUS_M: Final = 5_000.0
TARGET_CLUSTERS: Final = 25
USER_AGENT: Final = "earthmark/0.1 (research)"
RETRY_DELAYS: Final[tuple[float, ...]] = (1.0, 2.0, 4.0, 8.0, 16.0)


class HeldoutSelectionError(RuntimeError):
    """Raised when the NRHP selection cannot satisfy the contract."""


@dataclass(frozen=True, slots=True)
class NrhpSite:
    object_id: int
    name: str
    lat: float
    lon: float
    county: str


@dataclass(frozen=True, slots=True)
class HeldoutCluster:
    cluster_id: int
    site: NrhpSite
    aoi_name: str
    center_lat: float
    center_lon: float
    members: tuple[NrhpSite, ...]


def _site_from_feature(feature: dict[str, object]) -> NrhpSite | None:
    attrs = feature.get("attributes")
    geometry = feature.get("geometry")
    if not isinstance(attrs, dict) or not isinstance(geometry, dict):
        return None
    object_id = attrs.get("OBJECTID") or attrs.get("ObjectID")
    lat = geometry.get("y")
    lon = geometry.get("x")
    if object_id is None or lat is None or lon is None:
        return None
    try:
        return NrhpSite(
            object_id=int(cast("int", object_id)),
            name=str(attrs.get("RESNAME") or attrs.get("Resource_Name") or attrs.get("Name") or ""),
            lat=float(cast("float", lat)),
            lon=float(cast("float", lon)),
            county=str(attrs.get("County") or ""),
        )
    except TypeError, ValueError:
        return None


async def fetch_nrhp_sites(
    *,
    where: str = WHERE,
    max_records: int = MAX_RECORDS,
) -> list[NrhpSite]:
    """Fetch all matching NRHP points, sorted by OBJECTID."""
    sites: list[NrhpSite] = []
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120.0), headers={"User-Agent": USER_AGENT}
    ) as client:
        offset = 0
        while offset < max_records:
            params = {
                "where": where,
                "outFields": "OBJECTID,RESNAME,County,State,ResType,NumCSite",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "json",
                "resultOffset": offset,
                "resultRecordCount": PAGE_SIZE,
                "orderByFields": "OBJECTID ASC",
            }
            payload = None
            for attempt, delay in enumerate((*RETRY_DELAYS, 0.0)):
                try:
                    response = await client.get(NRHP_LAYER_URL, params=params)
                    response.raise_for_status()
                    payload = response.json()
                    break
                except httpx.HTTPError, ValueError:
                    if attempt == len(RETRY_DELAYS):
                        raise
                    await anyio.sleep(delay)
            if not isinstance(payload, dict):
                break
            features = payload.get("features")
            if not isinstance(features, list) or not features:
                break
            for feature in features:
                if isinstance(feature, dict):
                    site = _site_from_feature(feature)
                    if site is not None:
                        sites.append(site)
            if len(features) < PAGE_SIZE:
                break
            offset += PAGE_SIZE
    sites.sort(key=lambda site: site.object_id)
    return sites


def _inside_any_aoi(site: NrhpSite, cfg: RegionConfig, names: Sequence[str]) -> str | None:
    for name in names:
        bbox = aoi_bbox(cfg, name)
        if bbox[0] <= site.lon <= bbox[2] and bbox[1] <= site.lat <= bbox[3]:
            return name
    return None


def _near_any_aoi(site: NrhpSite, cfg: RegionConfig, names: Sequence[str]) -> str | None:
    for name in names:
        bbox = aoi_bbox(cfg, name)
        center_lat = (bbox[1] + bbox[3]) / 2.0
        center_lon = (bbox[0] + bbox[2]) / 2.0
        if haversine_m(site.lat, site.lon, center_lat, center_lon) <= EXCLUSION_RADIUS_M:
            return name
    return None


def select_clusters(
    sites: Sequence[NrhpSite], target: int = TARGET_CLUSTERS
) -> list[HeldoutCluster]:
    """Greedy 10 km clustering over OBJECTID order; first ``target`` clusters."""
    clusters: list[list[NrhpSite]] = []
    for site in sites:
        assigned = False
        for members in clusters:
            if haversine_m(site.lat, site.lon, members[0].lat, members[0].lon) <= CLUSTER_RADIUS_M:
                members.append(site)
                assigned = True
                break
        if not assigned:
            clusters.append([site])
        if len(clusters) >= target and assigned is False:
            break
    selected: list[HeldoutCluster] = []
    for index, members in enumerate(clusters[:target]):
        anchor = members[0]
        selected.append(
            HeldoutCluster(
                cluster_id=index + 1,
                site=anchor,
                aoi_name=f"heldout_{index + 1:02d}",
                center_lat=anchor.lat,
                center_lon=anchor.lon,
                members=tuple(members),
            )
        )
    return selected


def _window(
    lat: float, lon: float, half_m: float = AOI_HALF_M
) -> tuple[float, float, float, float]:
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


async def write_selection(
    cfg: RegionConfig,
    out_dir: Path,
    *,
    target: int = TARGET_CLUSTERS,
) -> tuple[Path, Path, list[HeldoutCluster]]:
    """Write heldout_selection.csv and a companion AOI YAML."""
    training_names = [
        name
        for name, aoi in cfg.aois.items()
        if aoi.role in {"train", "validation", "sample", "heldout", "train_negative"}
    ]
    sample_names = [name for name in cfg.aois if cfg.aois[name].role == "sample"]
    eligible: list[NrhpSite] = []
    excluded: list[dict[str, object]] = []
    for site in await fetch_nrhp_sites():
        in_sample = _inside_any_aoi(site, cfg, sample_names)
        near_sample = _near_any_aoi(site, cfg, sample_names)
        near_train = _near_any_aoi(site, cfg, training_names)
        reason = ""
        if in_sample is not None:
            reason = f"inside sample AOI {in_sample}"
        elif near_sample is not None:
            reason = f"within {EXCLUSION_RADIUS_M:.0f} m of sample AOI {near_sample}"
        elif near_train is not None:
            reason = f"within {EXCLUSION_RADIUS_M:.0f} m of training AOI {near_train}"
        if reason:
            excluded.append(
                {
                    "object_id": site.object_id,
                    "name": site.name,
                    "lat": site.lat,
                    "lon": site.lon,
                    "reason": reason,
                }
            )
            continue
        eligible.append(site)
    clusters = select_clusters(eligible, target=target)
    if len(clusters) < target:
        msg = f"only {len(clusters)} eligible clusters, need {target}"
        raise HeldoutSelectionError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "heldout_selection.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "object_id",
                "name",
                "lat",
                "lon",
                "county",
                "cluster_id",
                "aoi",
                "status",
                "reason",
            ]
        )
        for site in eligible:
            cluster = next(
                (candidate for candidate in clusters if site in candidate.members),
                None,
            )
            if cluster is None:
                writer.writerow(
                    [
                        site.object_id,
                        site.name,
                        site.lat,
                        site.lon,
                        site.county,
                        "",
                        "",
                        "eligible",
                        "",
                    ]
                )
            else:
                writer.writerow(
                    [
                        site.object_id,
                        site.name,
                        site.lat,
                        site.lon,
                        site.county,
                        cluster.cluster_id,
                        cluster.aoi_name,
                        "selected",
                        "",
                    ]
                )
        for item in excluded:
            writer.writerow(
                [
                    item["object_id"],
                    item["name"],
                    item["lat"],
                    item["lon"],
                    "",
                    "",
                    "",
                    "excluded",
                    item["reason"],
                ]
            )
    yaml_path = out_dir / "az_hires_heldout.yaml"
    lines = [
        "region: az_hires_heldout",
        "name: Arizona hi-res held-out",
        "state: ARIZONA",
        "bounds: [-114.82, 31.33, -109.04, 37.00]",
        "resolution_m: 1.0",
        "data_root: data_hires",
        "metric_crs: EPSG:32612",
        "source: 3dep",
        "aois:",
    ]
    for cluster in clusters:
        bbox = _window(cluster.center_lat, cluster.center_lon)
        lines.extend(
            [
                f"  {cluster.aoi_name}:",
                f"    bbox: [{bbox[0]:.6f}, {bbox[1]:.6f}, {bbox[2]:.6f}, {bbox[3]:.6f}]",
                "    role: heldout",
                "    sensitivity: public",
            ]
        )
    lines.append("test_sites:")
    lines.extend(f"  - {cluster.aoi_name}" for cluster in clusters)
    lines.append("seed_coordinates: {}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "eligible_sites": len(eligible),
        "excluded_sites": len(excluded),
        "clusters": [
            {
                "cluster_id": cluster.cluster_id,
                "aoi": cluster.aoi_name,
                "anchor_object_id": cluster.site.object_id,
                "anchor_lat": cluster.center_lat,
                "anchor_lon": cluster.center_lon,
                "members": len(cluster.members),
            }
            for cluster in clusters
        ],
        "note": "AOI selection only; polygons must still be drawn and adjudicated",
    }
    (out_dir / "heldout_selection.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return csv_path, yaml_path, clusters


def merge_region_config(base: Path, heldout: Path, out: Path) -> Path:
    """Append heldout AOIs to a region YAML without rewriting the base."""
    import yaml

    base_payload = yaml.safe_load(base.read_text(encoding="utf-8"))
    held_payload = yaml.safe_load(heldout.read_text(encoding="utf-8"))
    if not isinstance(base_payload, dict) or not isinstance(held_payload, dict):
        msg = "region configs must be mappings"
        raise HeldoutSelectionError(msg)
    aois = base_payload.get("aois", {})
    if not isinstance(aois, dict):
        msg = "base region aois must be a mapping"
        raise HeldoutSelectionError(msg)
    aois.update(held_payload.get("aois", {}))
    base_payload["aois"] = aois
    base_payload["test_sites"] = list(
        dict.fromkeys([*base_payload.get("test_sites", []), *held_payload.get("test_sites", [])])
    )
    out.write_text(cast("str", yaml.safe_dump(base_payload, sort_keys=False)), encoding="utf-8")
    return out

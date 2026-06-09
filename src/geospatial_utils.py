"""
geospatial_utils.py

Geospatial helper utilities: coordinate handling, bounding box operations,
and GeoDataFrame utilities used throughout the analysis.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box, Point, Polygon


def make_bbox_polygon(bbox: tuple[float, float, float, float]) -> Polygon:
    """
    Create a Shapely Polygon from a bounding box tuple.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        Shapely Polygon.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    return box(min_lon, min_lat, max_lon, max_lat)


def bbox_to_coords(bbox: tuple[float, float, float, float]) -> list[list[float]]:
    """
    Convert a bounding box tuple to a list of [lon, lat] coordinate pairs
    suitable for Earth Engine geometry construction.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        List of [lon, lat] coordinates (closed ring).
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    return [
        [min_lon, min_lat],
        [max_lon, min_lat],
        [max_lon, max_lat],
        [min_lon, max_lat],
        [min_lon, min_lat],
    ]


def bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """
    Return the center (lon, lat) of a bounding box.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        (center_lon, center_lat)
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    return ((min_lon + max_lon) / 2, (min_lat + max_lat) / 2)


def bbox_area_km2(bbox: tuple[float, float, float, float]) -> float:
    """
    Approximate bounding box area in square kilometers.
    Uses simple degree-to-km conversion (1 deg lat ≈ 111 km).
    Not exact but sufficient for display purposes.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        Approximate area in km².
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    lat_center = (min_lat + max_lat) / 2
    km_per_lon_deg = 111.32 * np.cos(np.radians(lat_center))
    km_per_lat_deg = 110.574
    width_km = (max_lon - min_lon) * km_per_lon_deg
    height_km = (max_lat - min_lat) * km_per_lat_deg
    return round(width_km * height_km, 1)


def describe_bbox(bbox: tuple[float, float, float, float]) -> str:
    """
    Return a human-readable description of a bounding box.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        Formatted string.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    area = bbox_area_km2(bbox)
    return (
        f"Bounds: [{min_lon:.3f}°W, {min_lat:.3f}°N] to [{max_lon:.3f}°W, {max_lat:.3f}°N] | "
        f"Area: ~{area:,} km²"
    )


def clip_gdf_to_bbox(
    gdf: gpd.GeoDataFrame, bbox: tuple[float, float, float, float]
) -> gpd.GeoDataFrame:
    """
    Clip a GeoDataFrame to a bounding box polygon.

    Args:
        gdf: Input GeoDataFrame (must be in EPSG:4326).
        bbox: (min_lon, min_lat, max_lon, max_lat)

    Returns:
        GeoDataFrame with rows inside the bounding box.
    """
    poly = make_bbox_polygon(bbox)
    return gdf[gdf.geometry.within(poly)].copy().reset_index(drop=True)


def parse_firms_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse FIRMS acquisition date and time into a single datetime column.

    FIRMS acq_time is an integer HHMM (e.g., 930 = 09:30, 1445 = 14:45).

    Args:
        df: FIRMS DataFrame with acq_date and acq_time columns.

    Returns:
        DataFrame with added acq_datetime column.
    """
    if "acq_time" not in df.columns:
        df["acq_datetime"] = pd.to_datetime(df["acq_date"])
        return df

    time_str = df["acq_time"].astype(str).str.zfill(4)
    hours = time_str.str[:2]
    minutes = time_str.str[2:]
    datetime_str = df["acq_date"].astype(str) + " " + hours + ":" + minutes
    df["acq_datetime"] = pd.to_datetime(datetime_str, errors="coerce")
    return df

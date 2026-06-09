"""
firms_loader.py

Load and process NASA FIRMS active fire detection data.
Supports both CSV file input and FIRMS Web Fire Mapper API.

FIRMS data documentation: https://firms.modaps.eosdis.nasa.gov/
"""

import os
import requests
import pandas as pd
import geopandas as gpd
from pathlib import Path
from dotenv import load_dotenv
from shapely.geometry import Point, box

load_dotenv()

# Expected FIRMS CSV column names (MODIS and VIIRS share most columns)
FIRMS_COLUMN_MAP = {
    "latitude": "latitude",
    "longitude": "longitude",
    "brightness": "brightness",
    "scan": "scan",
    "track": "track",
    "acq_date": "acq_date",
    "acq_time": "acq_time",
    "satellite": "satellite",
    "instrument": "instrument",
    "confidence": "confidence",
    "version": "version",
    "bright_t31": "bright_t31",
    "frp": "frp",           # Fire Radiative Power (MW)
    "daynight": "daynight",
    # VIIRS-specific
    "bright_ti4": "bright_ti4",
    "bright_ti5": "bright_ti5",
    "type": "type",
}

FIRMS_REQUIRED = ["latitude", "longitude", "acq_date"]


def load_firms_csv(filepath: str | Path) -> pd.DataFrame:
    """
    Load a FIRMS active fire detection CSV file.

    Args:
        filepath: Path to the FIRMS CSV file (e.g., data/raw/firms_active_fire.csv)

    Returns:
        DataFrame with standardized columns and parsed dates.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"FIRMS CSV not found at: {filepath}\n"
            "Download FIRMS data from https://firms.modaps.eosdis.nasa.gov/download/ "
            "and place it at data/raw/firms_active_fire.csv"
        )

    df = pd.read_csv(filepath, low_memory=False)

    # Normalize column names to lowercase
    df.columns = df.columns.str.strip().str.lower()

    missing = [c for c in FIRMS_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"FIRMS CSV is missing required columns: {missing}")

    df["acq_date"] = pd.to_datetime(df["acq_date"])

    # Numeric coercion for measurement columns — but NOT confidence.
    # confidence is preserved exactly as provided (may be numeric 0–100 or
    # categorical 'l'/'n'/'h' depending on product and vintage).
    # A separate confidence_numeric column is added for filtering/statistics.
    for col in ["latitude", "longitude", "brightness", "frp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "confidence" in df.columns:
        df["confidence_numeric"] = pd.to_numeric(df["confidence"], errors="coerce")

    print(f"Loaded {len(df):,} FIRMS detections from {filepath.name}")
    return df


def fetch_firms_api(
    area: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    product: str = "MODIS_NRT",
    map_key: str | None = None,
) -> pd.DataFrame:
    """
    Fetch FIRMS active fire detections from the FIRMS Web Fire Mapper API.

    Args:
        area: Bounding box (min_lon, min_lat, max_lon, max_lat)
        start_date: Start date string 'YYYY-MM-DD'
        end_date: End date string 'YYYY-MM-DD'
        product: FIRMS product name (MODIS_NRT, VIIRS_SNPP_NRT, etc.)
        map_key: FIRMS API MAP_KEY. If None, reads from FIRMS_MAP_KEY env var.

    Returns:
        DataFrame of fire detections, or raises an error if API is unavailable.

    Notes:
        The FIRMS API requires a free MAP_KEY from:
        https://firms.modaps.eosdis.nasa.gov/api/map_key/
        Date range must be <= 10 days for NRT products.
        For longer periods, use the archive download or CSV method.
    """
    key = map_key or os.getenv("FIRMS_MAP_KEY")
    if not key or key == "your_firms_api_key_here":
        raise EnvironmentError(
            "FIRMS_MAP_KEY not set. Add your key to .env or pass map_key=... \n"
            "Register at: https://firms.modaps.eosdis.nasa.gov/api/map_key/"
        )

    min_lon, min_lat, max_lon, max_lat = area
    area_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"

    # Calculate day count from date range
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    day_range = (end - start).days + 1

    # FIRMS API endpoint for CSV
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{key}/{product}/{area_str}/{day_range}/{start_date}"
    )

    print(f"Fetching FIRMS data from API for {product}, {start_date} to {end_date}...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    if "Invalid" in resp.text or "Error" in resp.text[:100]:
        raise ValueError(f"FIRMS API returned an error: {resp.text[:200]}")

    from io import StringIO
    df = pd.read_csv(StringIO(resp.text))
    df.columns = df.columns.str.strip().str.lower()
    df["acq_date"] = pd.to_datetime(df["acq_date"])

    for col in ["latitude", "longitude", "brightness", "frp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "confidence" in df.columns:
        df["confidence_numeric"] = pd.to_numeric(df["confidence"], errors="coerce")

    print(f"Retrieved {len(df):,} FIRMS detections via API")
    return df


def filter_firms(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    bbox: tuple[float, float, float, float] | None = None,
    min_confidence: int | None = None,
) -> pd.DataFrame:
    """
    Filter FIRMS detections by date range, bounding box, and confidence.

    Args:
        df: Raw FIRMS DataFrame.
        start_date: Filter start date 'YYYY-MM-DD'.
        end_date: Filter end date 'YYYY-MM-DD'.
        bbox: Optional (min_lon, min_lat, max_lon, max_lat) bounding box.
        min_confidence: Optional minimum confidence value (0-100).
                        For MODIS, confidence is categorical ('l','n','h') or numeric.

    Returns:
        Filtered DataFrame.
    """
    mask = (df["acq_date"] >= pd.Timestamp(start_date)) & (
        df["acq_date"] <= pd.Timestamp(end_date)
    )
    df = df[mask].copy()

    if bbox is not None:
        min_lon, min_lat, max_lon, max_lat = bbox
        df = df[
            (df["longitude"] >= min_lon)
            & (df["longitude"] <= max_lon)
            & (df["latitude"] >= min_lat)
            & (df["latitude"] <= max_lat)
        ]

    # Filter by numeric confidence when possible.
    # Use confidence_numeric (added by load_firms_csv / fetch_firms_api) if present;
    # otherwise attempt inline conversion without overwriting the original column.
    # Rows with categorical-only confidence (e.g. 'l'/'n'/'h') that cannot be
    # converted are retained rather than silently dropped.
    if min_confidence is not None and "confidence" in df.columns:
        if "confidence_numeric" in df.columns:
            conf_numeric = df["confidence_numeric"]
        else:
            conf_numeric = pd.to_numeric(df["confidence"], errors="coerce")
        numeric_mask = conf_numeric.notna()
        if numeric_mask.any():
            df = df[~numeric_mask | (conf_numeric >= min_confidence)]

    print(f"Filtered to {len(df):,} FIRMS detections ({start_date} to {end_date})")
    return df.reset_index(drop=True)


def to_geodataframe(df: pd.DataFrame, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """
    Convert a FIRMS DataFrame to a GeoDataFrame with point geometries.

    Args:
        df: FIRMS DataFrame with latitude and longitude columns.
        crs: Coordinate reference system string.

    Returns:
        GeoDataFrame with Point geometry column.
    """
    geometry = [Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=crs)
    return gdf


def get_bounding_box(
    gdf: gpd.GeoDataFrame, buffer_deg: float = 0.25
) -> tuple[float, float, float, float]:
    """
    Calculate the bounding box of fire detections with an optional buffer.

    Args:
        gdf: GeoDataFrame of fire detections.
        buffer_deg: Buffer in decimal degrees to expand the bounding box.

    Returns:
        Tuple (min_lon, min_lat, max_lon, max_lat).
    """
    bounds = gdf.total_bounds  # [min_lon, min_lat, max_lon, max_lat]
    min_lon = bounds[0] - buffer_deg
    min_lat = bounds[1] - buffer_deg
    max_lon = bounds[2] + buffer_deg
    max_lat = bounds[3] + buffer_deg
    return (min_lon, min_lat, max_lon, max_lat)


def fire_detection_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a daily fire detection summary table.

    Args:
        df: Filtered FIRMS DataFrame.

    Returns:
        DataFrame with daily detection counts, mean FRP, and mean brightness.
    """
    agg = {"latitude": "count"}
    if "frp" in df.columns:
        agg["frp"] = "mean"
    if "brightness" in df.columns:
        agg["brightness"] = "mean"

    summary = (
        df.groupby("acq_date")
        .agg(agg)
        .rename(columns={"latitude": "detection_count"})
        .reset_index()
    )
    summary["acq_date"] = summary["acq_date"].dt.strftime("%Y-%m-%d")

    if "frp" in summary.columns:
        summary["frp"] = summary["frp"].round(2)
    if "brightness" in summary.columns:
        summary["brightness"] = summary["brightness"].round(2)

    return summary

"""
analysis.py

Analysis functions for the NASA FIRMS wildfire activity project.

Primary workflow: FIRMS-only (no Google Earth Engine required).
GEE/NDVI functions are retained at the bottom for use by the optional extension.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path


# ════════════════════════════════════════════════════════════════════════════
# PRIMARY WORKFLOW — FIRMS-only analysis
# ════════════════════════════════════════════════════════════════════════════

def build_fire_detection_summary(
    gdf: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
    study_area_name: str = "Study Area",
) -> pd.DataFrame:
    """
    Build an overall fire detection summary table (one row of key statistics).

    Args:
        gdf: Filtered FIRMS GeoDataFrame.
        bbox: Study area bounding box (min_lon, min_lat, max_lon, max_lat).
        study_area_name: Label for the study area.

    Returns:
        Single-row DataFrame with summary statistics.
    """
    row: dict = {
        "study_area": study_area_name,
        "total_detections": len(gdf),
        "date_start": gdf["acq_date"].min().strftime("%Y-%m-%d") if "acq_date" in gdf.columns else None,
        "date_end":   gdf["acq_date"].max().strftime("%Y-%m-%d") if "acq_date" in gdf.columns else None,
        "days_with_detections": gdf["acq_date"].nunique() if "acq_date" in gdf.columns else None,
        "bbox_min_lon": round(bbox[0], 4),
        "bbox_min_lat": round(bbox[1], 4),
        "bbox_max_lon": round(bbox[2], 4),
        "bbox_max_lat": round(bbox[3], 4),
    }

    if "satellite" in gdf.columns:
        for sat, cnt in gdf["satellite"].value_counts().items():
            row[f"detections_{sat.lower().replace(' ', '_')}"] = int(cnt)

    if "frp" in gdf.columns and gdf["frp"].notna().any():
        frp = gdf["frp"].dropna()
        row["frp_mean_mw"]   = round(frp.mean(), 2)
        row["frp_median_mw"] = round(frp.median(), 2)
        row["frp_max_mw"]    = round(frp.max(), 2)
        row["frp_total_mw"]  = round(frp.sum(), 1)

    if "brightness" in gdf.columns and gdf["brightness"].notna().any():
        bright = gdf["brightness"].dropna()
        row["brightness_mean_k"]   = round(bright.mean(), 2)
        row["brightness_median_k"] = round(bright.median(), 2)
        row["brightness_max_k"]    = round(bright.max(), 2)

    if "confidence_numeric" in gdf.columns or "confidence" in gdf.columns:
        conf_numeric = (
            gdf["confidence_numeric"]
            if "confidence_numeric" in gdf.columns
            else pd.to_numeric(gdf["confidence"], errors="coerce")
        )
        if conf_numeric.notna().mean() > 0.5:
            row["confidence_mean"] = round(conf_numeric.mean(), 1)
            row["pct_high_confidence"] = round(
                (conf_numeric >= 66).sum() / conf_numeric.notna().sum() * 100, 1
            )

    return pd.DataFrame([row])


def build_daily_fire_activity(
    df: pd.DataFrame,
    study_area_name: str = "Study Area",
) -> pd.DataFrame:
    """
    Build a daily fire activity table with detection counts and measurement statistics.

    Args:
        df: Filtered FIRMS DataFrame with acq_date column.
        study_area_name: Label inserted as first column.

    Returns:
        DataFrame with one row per day containing:
          - detection_count
          - frp_mean, frp_max, frp_total  (if FRP available)
          - brightness_mean, brightness_max  (if brightness available)
          - confidence_mean  (if confidence available)
          - daynight_day_pct  (if daynight available)
    """
    agg_dict: dict = {"latitude": "count"}

    if "frp" in df.columns and df["frp"].notna().any():
        agg_dict["frp"] = ["mean", "max", "sum"]
    if "brightness" in df.columns and df["brightness"].notna().any():
        agg_dict["brightness"] = ["mean", "max"]

    conf_numeric = None
    if "confidence_numeric" in df.columns or "confidence" in df.columns:
        conf_numeric = (
            df["confidence_numeric"]
            if "confidence_numeric" in df.columns
            else pd.to_numeric(df["confidence"], errors="coerce")
        )
        if conf_numeric.notna().mean() > 0.5:
            df = df.copy()
            df["_conf_num"] = conf_numeric
            agg_dict["_conf_num"] = "mean"

    grouped = df.groupby("acq_date").agg(agg_dict)

    # Flatten multi-level columns
    grouped.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c
        for c in grouped.columns
    ]
    grouped = grouped.rename(columns={
        "latitude_count": "detection_count",
        "frp_mean":       "frp_mean_mw",
        "frp_max":        "frp_max_mw",
        "frp_sum":        "frp_total_mw",
        "brightness_mean": "brightness_mean_k",
        "brightness_max":  "brightness_max_k",
        "_conf_num_mean":  "confidence_mean",
    })

    # Day/Night breakdown
    if "daynight" in df.columns:
        day_pct = (
            df[df["daynight"].str.upper() == "D"]
            .groupby("acq_date")
            .size()
            .div(df.groupby("acq_date").size())
            .mul(100)
            .round(1)
        )
        grouped["pct_daytime"] = day_pct

    grouped = grouped.reset_index()
    grouped["acq_date"] = grouped["acq_date"].dt.strftime("%Y-%m-%d")

    # Round numeric columns
    for col in grouped.select_dtypes(include="float64").columns:
        grouped[col] = grouped[col].round(2)

    grouped.insert(0, "study_area", study_area_name)
    return grouped


def fire_detection_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a simple daily fire detection summary table (detection count + mean FRP + mean brightness).
    Kept for backward compatibility with the notebook summary CSV.

    Args:
        df: FIRMS DataFrame.

    Returns:
        DataFrame with daily detection counts.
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

    for col in ["frp", "brightness"]:
        if col in summary.columns:
            summary[col] = summary[col].round(2)
    return summary


def print_firms_summary(
    gdf: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
    study_area_name: str = "Study Area",
) -> None:
    """
    Print a formatted console summary of FIRMS fire detection results.
    """
    print("\n" + "═" * 62)
    print("  NASA FIRMS WILDFIRE ACTIVITY ANALYSIS — SUMMARY")
    print("═" * 62)

    print(f"\n  Study Area: {study_area_name}")
    print(f"  Bounding Box:")
    print(f"    Lon: {bbox[0]:.3f}° to {bbox[2]:.3f}°")
    print(f"    Lat: {bbox[1]:.3f}° to {bbox[3]:.3f}°")

    print(f"\n  FIRMS Active Fire Detections:")
    print(f"    Total detections:   {len(gdf):,}")
    if "acq_date" in gdf.columns:
        print(f"    Date range:         {gdf['acq_date'].min().strftime('%Y-%m-%d')} "
              f"to {gdf['acq_date'].max().strftime('%Y-%m-%d')}")
        print(f"    Days with fires:    {gdf['acq_date'].nunique()}")

    if "satellite" in gdf.columns:
        print(f"    Satellite breakdown:")
        for sat, cnt in gdf["satellite"].value_counts().items():
            print(f"      {sat}: {cnt:,}")

    if "frp" in gdf.columns and gdf["frp"].notna().any():
        frp = gdf["frp"].dropna()
        print(f"\n  Fire Radiative Power (FRP):")
        print(f"    Mean FRP:    {frp.mean():.1f} MW")
        print(f"    Median FRP:  {frp.median():.1f} MW")
        print(f"    Max FRP:     {frp.max():.1f} MW")
        print(f"    Total FRP:   {frp.sum():.0f} MW (cumulative)")

    if "brightness" in gdf.columns and gdf["brightness"].notna().any():
        bright = gdf["brightness"].dropna()
        print(f"\n  Brightness Temperature:")
        print(f"    Mean:  {bright.mean():.1f} K")
        print(f"    Max:   {bright.max():.1f} K")

    if "confidence_numeric" in gdf.columns or "confidence" in gdf.columns:
        conf = (
            gdf["confidence_numeric"]
            if "confidence_numeric" in gdf.columns
            else pd.to_numeric(gdf["confidence"], errors="coerce")
        ).dropna()
        if len(conf) > 0:
            pct_high = (conf >= 66).sum() / len(conf) * 100
            print(f"\n  Detection Confidence:")
            print(f"    Mean confidence: {conf.mean():.1f}")
            print(f"    High-confidence detections (≥66): {pct_high:.1f}%")

    print("\n" + "═" * 62 + "\n")


# ════════════════════════════════════════════════════════════════════════════
# OPTIONAL GEE EXTENSION — NDVI analysis (requires Google Earth Engine)
# ════════════════════════════════════════════════════════════════════════════

def build_ndvi_summary_table(
    pre_stats: dict,
    post_stats: dict,
    change_stats: dict,
    pre_period: tuple[str, str],
    post_period: tuple[str, str],
    study_area_name: str = "Study Area",
) -> pd.DataFrame:
    """
    Build NDVI summary statistics DataFrame. (GEE extension)
    """
    def extract(stats: dict) -> dict:
        result = {}
        for key, val in stats.items():
            if "mean" in key.lower():
                result["mean"] = round(val, 4) if val is not None else None
            elif "min" in key.lower():
                result["min"] = round(val, 4) if val is not None else None
            elif "max" in key.lower():
                result["max"] = round(val, 4) if val is not None else None
            elif "stddev" in key.lower() or "std" in key.lower():
                result["std"] = round(val, 4) if val is not None else None
        return result

    pre = extract(pre_stats)
    post = extract(post_stats)
    chg = extract(change_stats)

    rows = []
    for metric in ["mean", "min", "max", "std"]:
        rows.append({
            "metric": metric.upper(),
            f"pre_fire ({pre_period[0]} – {pre_period[1]})": pre.get(metric),
            f"post_fire ({post_period[0]} – {post_period[1]})": post.get(metric),
            "ndvi_change (post − pre)": chg.get(metric),
        })

    pre_mean = pre.get("mean")
    post_mean = post.get("mean")
    pct = round(((post_mean - pre_mean) / abs(pre_mean)) * 100, 2) if pre_mean and post_mean else None

    rows.append({
        "metric": "PCT_CHANGE",
        f"pre_fire ({pre_period[0]} – {pre_period[1]})": None,
        f"post_fire ({post_period[0]} – {post_period[1]})": None,
        "ndvi_change (post − pre)": pct,
    })

    df = pd.DataFrame(rows)
    df.insert(0, "study_area", study_area_name)
    return df


def interpret_ndvi_change(mean_change: float, pct_change: float | None = None) -> str:
    """Plain-language interpretation of NDVI change. (GEE extension)"""
    direction = "decreased" if mean_change < 0 else "increased"
    magnitude = abs(mean_change)
    severity = (
        "minimal" if magnitude < 0.02 else
        "moderate" if magnitude < 0.08 else
        "substantial" if magnitude < 0.15 else
        "severe"
    )
    text = (
        f"Mean NDVI {direction} by {mean_change:+.4f} across the study area, "
        f"suggesting {severity} vegetation change."
    )
    if pct_change is not None:
        text += f" This represents a {pct_change:+.1f}% change relative to the pre-fire period."
    if mean_change < -0.05:
        text += (
            "\n\nThe negative NDVI change is consistent with vegetation stress or loss "
            "associated with wildfire activity. NDVI is sensitive to seasonality, drought, "
            "and cloud contamination and should be interpreted alongside fire perimeter data."
        )
    elif mean_change > 0.05:
        text += (
            "\n\nThe positive NDVI change may indicate post-fire vegetation recovery, "
            "seasonal greenup, or reduced smoke and aerosol interference post-fire."
        )
    else:
        text += (
            "\n\nThe small magnitude of change may reflect limited fire impact in this area, "
            "or MODIS spatial averaging effects across burned and unburned pixels."
        )
    return text

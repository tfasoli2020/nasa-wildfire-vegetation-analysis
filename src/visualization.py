"""
visualization.py

Static and interactive visualization functions for FIRMS fire detection analysis.

Primary workflow: FIRMS-only (pandas / GeoPandas / matplotlib / folium).
No Google Earth Engine required for any function in the primary workflow.

The NDVI functions (plot_ndvi_before_after_bar, plot_ndvi_change_distribution,
make_ndvi_geemap) are retained for use by the optional GEE extension only.
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd
from pathlib import Path
from shapely.geometry import box

matplotlib.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "grid.linewidth": 0.5,
})

_SOURCE_NOTE = "Source: NASA FIRMS MODIS/VIIRS"


def _save(fig: plt.Figure, output_path) -> None:
    """Save figure to disk, creating parent dirs as needed."""
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Saved: {output_path}")


# ════════════════════════════════════════════════════════════════════════════
# PRIMARY WORKFLOW — FIRMS-only figures (no GEE required)
# ════════════════════════════════════════════════════════════════════════════

def plot_fire_detections_map(
    gdf: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
    title: str = "NASA FIRMS Active Fire Detections",
    output_path=None,
) -> plt.Figure:
    """
    Static scatter map of FIRMS active fire detections colored by FRP or brightness.
    """
    fig, ax = plt.subplots(figsize=(12, 9), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    # Study-area bounding box outline
    bbox_poly = box(*bbox)
    gpd.GeoDataFrame(geometry=[bbox_poly], crs="EPSG:4326").boundary.plot(
        ax=ax, color="#30363d", linewidth=1, linestyle="--"
    )

    color_col = "frp" if "frp" in gdf.columns and gdf["frp"].notna().any() else "brightness"
    vals = gdf[color_col] if color_col in gdf.columns else None

    if vals is not None and vals.notna().any():
        vmin = max(1, float(vals.dropna().min()))
        vmax = float(vals.dropna().max())
        scatter = ax.scatter(
            gdf.geometry.x, gdf.geometry.y,
            c=vals, cmap="hot", s=8, alpha=0.75,
            norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
        )
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.01)
        cbar_label = "Fire Radiative Power (MW)" if color_col == "frp" else "Brightness Temperature (K)"
        cbar.set_label(cbar_label, color="#8b949e", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="#8b949e")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")
    else:
        ax.scatter(gdf.geometry.x, gdf.geometry.y, c="#ff6b35", s=8, alpha=0.75)

    min_lon, min_lat, max_lon, max_lat = bbox
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    ax.set_xlabel("Longitude", fontsize=10)
    ax.set_ylabel("Latitude", fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#e6edf3")
    ax.grid(True, alpha=0.3)

    date_range = ""
    if "acq_date" in gdf.columns:
        d_min = gdf["acq_date"].min()
        d_max = gdf["acq_date"].max()
        date_range = f"\n{d_min.strftime('%Y-%m-%d')} – {d_max.strftime('%Y-%m-%d')}"

    ax.text(0.01, 0.01, f"{len(gdf):,} detections{date_range}\n{_SOURCE_NOTE}",
            transform=ax.transAxes, fontsize=8, color="#8b949e", va="bottom")

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def plot_fire_timeseries(
    df: pd.DataFrame,
    title: str = "Daily Active Fire Detections",
    output_path=None,
) -> plt.Figure:
    """
    Two-panel figure: daily detection count (top) + mean FRP bar (bottom).
    If FRP is unavailable the bottom panel is omitted.
    """
    daily = df.groupby("acq_date").size().reset_index(name="detections")
    has_frp = "frp" in df.columns and df["frp"].notna().any()

    if has_frp:
        fig, (ax, ax2) = plt.subplots(
            2, 1, figsize=(14, 8), facecolor="#0d1117",
            gridspec_kw={"height_ratios": [3, 1]}
        )
    else:
        fig, ax = plt.subplots(figsize=(14, 5), facecolor="#0d1117")

    ax.fill_between(daily["acq_date"], daily["detections"], alpha=0.4, color="#ff6b35")
    ax.plot(daily["acq_date"], daily["detections"], color="#ff6b35", linewidth=1.5)
    ax.set_title(title, fontsize=14, fontweight="bold", color="#e6edf3", pad=10)
    ax.set_ylabel("Detection Count", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.3)
    ax.text(0.01, 0.01, _SOURCE_NOTE, transform=ax.transAxes,
            fontsize=8, color="#8b949e", va="bottom")

    if has_frp:
        daily_frp = df.groupby("acq_date")["frp"].mean()
        ax2.bar(daily_frp.index, daily_frp.values, color="#ff9500", alpha=0.7, width=0.8)
        ax2.set_ylabel("Mean FRP (MW)", fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def plot_frp_timeseries(
    df: pd.DataFrame,
    title: str = "Fire Radiative Power Over Time",
    output_path=None,
) -> plt.Figure:
    """
    Dedicated FRP figure: daily mean FRP (line) + daily max FRP (shaded area).
    Shows total daily detections as a secondary axis.

    Requires FRP column. If FRP is absent, prints a warning and returns None.
    """
    if "frp" not in df.columns or not df["frp"].notna().any():
        print("FRP column not available — skipping fire_radiative_power_timeseries.png")
        return None

    daily = (
        df.dropna(subset=["frp"])
        .groupby("acq_date")["frp"]
        .agg(mean_frp="mean", max_frp="max", detection_count="count")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(14, 6), facecolor="#0d1117")

    # Shaded max FRP band
    ax.fill_between(daily["acq_date"], daily["max_frp"],
                    alpha=0.15, color="#ff9500", label="Max FRP (daily)")
    ax.plot(daily["acq_date"], daily["mean_frp"],
            color="#ff9500", linewidth=2, label="Mean FRP (daily)")
    ax.plot(daily["acq_date"], daily["max_frp"],
            color="#ff6b35", linewidth=0.8, alpha=0.6, linestyle="--")

    # Detection count on secondary axis
    ax2 = ax.twinx()
    ax2.bar(daily["acq_date"], daily["detection_count"],
            color="#58a6ff", alpha=0.25, width=0.7, label="Detection count")
    ax2.set_ylabel("Detection Count", fontsize=9, color="#58a6ff")
    ax2.tick_params(axis="y", colors="#58a6ff")

    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Fire Radiative Power (MW)", fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", color="#e6edf3", pad=10)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper left")
    ax.text(0.01, 0.01, _SOURCE_NOTE, transform=ax.transAxes,
            fontsize=8, color="#8b949e", va="bottom")

    # Annotate peak FRP day
    peak_idx = daily["mean_frp"].idxmax()
    peak_row = daily.loc[peak_idx]
    ax.annotate(
        f"Peak mean FRP\n{peak_row['acq_date'].strftime('%Y-%m-%d')}\n{peak_row['mean_frp']:.0f} MW",
        xy=(peak_row["acq_date"], peak_row["mean_frp"]),
        xytext=(20, 20), textcoords="offset points",
        color="#ffa657", fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#ffa657", lw=0.8),
    )

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def plot_confidence_summary(
    gdf: gpd.GeoDataFrame,
    output_path=None,
) -> plt.Figure:
    """
    Bar chart of fire detections grouped by confidence level.

    Handles both numeric confidence (0–100, binned into Low/Nominal/High)
    and categorical confidence ('l'/'n'/'h') that FIRMS sometimes provides.
    """
    if "confidence" not in gdf.columns and "confidence_numeric" not in gdf.columns:
        print("Confidence column not available — skipping detections_by_confidence.png")
        return None

    # Prefer confidence_numeric (added by firms_loader) to avoid re-coercing
    # the original confidence column, which may contain categorical values.
    if "confidence_numeric" in gdf.columns:
        conf_numeric = gdf["confidence_numeric"]
    else:
        conf_numeric = pd.to_numeric(gdf["confidence"], errors="coerce")

    # Fall back to the raw confidence string for categorical display
    conf = gdf["confidence"] if "confidence" in gdf.columns else conf_numeric.astype(str)

    if conf_numeric.notna().mean() > 0.5:
        # Numeric confidence — bin into standard MODIS categories
        bins = [0, 30, 65, 100]
        labels = ["Low (0–30)", "Nominal (31–65)", "High (66–100)"]
        conf_cat = pd.cut(conf_numeric.dropna(), bins=bins, labels=labels, include_lowest=True)
        counts = conf_cat.value_counts().reindex(labels).fillna(0).astype(int)
        x_label = "Confidence Range (MODIS numeric)"
    else:
        # Categorical confidence
        cat_map = {"l": "Low", "n": "Nominal", "h": "High"}
        conf_cat = conf.str.lower().map(cat_map).fillna("Unknown")
        counts = conf_cat.value_counts()
        x_label = "Confidence Category"

    colors = ["#f85149", "#ffa657", "#2ea043"][:len(counts)]

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0d1117")
    bars = ax.bar(counts.index, counts.values, color=colors, alpha=0.85, width=0.55)

    for bar, val in zip(bars, counts.values):
        pct = val / counts.sum() * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.01,
            f"{val:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("Number of Detections", fontsize=10)
    ax.set_title("Fire Detections by Confidence Level", fontsize=14,
                 fontweight="bold", color="#e6edf3", pad=12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.text(0.01, 0.01, f"Total: {counts.sum():,} detections\n{_SOURCE_NOTE}",
            transform=ax.transAxes, fontsize=8, color="#8b949e", va="bottom")

    # Satellite breakdown inset if available
    if "satellite" in gdf.columns:
        sat_counts = gdf["satellite"].value_counts()
        sat_text = "Satellite breakdown:\n" + "\n".join(
            f"  {k}: {v:,}" for k, v in sat_counts.items()
        )
        ax.text(0.98, 0.97, sat_text, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#8b949e",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#161b22",
                          edgecolor="#30363d", alpha=0.8))

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def plot_brightness_distribution(
    gdf: gpd.GeoDataFrame,
    output_path=None,
) -> plt.Figure:
    """
    Histogram of brightness temperature (K) with summary statistics overlaid.
    Also shows FRP vs brightness scatter if FRP is available.
    """
    bright_col = None
    for col in ["brightness", "bright_ti4", "bright_t31"]:
        if col in gdf.columns and gdf[col].notna().any():
            bright_col = col
            break

    if bright_col is None:
        print("No brightness column found — skipping brightness_distribution.png")
        return None

    vals = gdf[bright_col].dropna()
    has_frp = "frp" in gdf.columns and gdf["frp"].notna().any()

    if has_frp:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0d1117")
    else:
        fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0d1117")

    # Histogram
    n_bins = min(60, max(20, len(vals) // 50))
    ax.hist(vals, bins=n_bins, color="#ff6b35", alpha=0.75, edgecolor="#0d1117", linewidth=0.3)
    ax.axvline(vals.mean(), color="#ffa657", linewidth=1.8, linestyle="--",
               label=f"Mean: {vals.mean():.1f} K")
    ax.axvline(vals.median(), color="#58a6ff", linewidth=1.8, linestyle=":",
               label=f"Median: {vals.median():.1f} K")

    ax.set_xlabel(f"{bright_col.replace('_', ' ').title()} (K)", fontsize=10)
    ax.set_ylabel("Detection Count", fontsize=10)
    ax.set_title("Brightness Temperature Distribution", fontsize=13,
                 fontweight="bold", color="#e6edf3", pad=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    stats_text = (
        f"n = {len(vals):,}\n"
        f"Min: {vals.min():.1f} K\n"
        f"Max: {vals.max():.1f} K\n"
        f"Std: {vals.std():.1f} K"
    )
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#8b949e",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#161b22",
                      edgecolor="#30363d", alpha=0.8))
    ax.text(0.01, 0.01, _SOURCE_NOTE, transform=ax.transAxes,
            fontsize=8, color="#8b949e", va="bottom")

    # FRP vs Brightness scatter
    if has_frp:
        frp_vals = gdf["frp"].dropna()
        shared = gdf[[bright_col, "frp"]].dropna()
        # Sample down if very large
        if len(shared) > 5000:
            shared = shared.sample(5000, random_state=42)

        ax2.scatter(
            shared[bright_col], shared["frp"],
            c=shared["frp"], cmap="hot",
            s=4, alpha=0.5,
            norm=mcolors.LogNorm(vmin=max(1, shared["frp"].min()),
                                 vmax=shared["frp"].max()),
        )
        ax2.set_xlabel(f"{bright_col.replace('_', ' ').title()} (K)", fontsize=10)
        ax2.set_ylabel("Fire Radiative Power (MW)", fontsize=10)
        ax2.set_title("Brightness Temperature vs FRP", fontsize=13,
                      fontweight="bold", color="#e6edf3", pad=10)
        ax2.set_yscale("log")
        ax2.grid(True, alpha=0.3)
        ax2.text(0.01, 0.01, _SOURCE_NOTE, transform=ax2.transAxes,
                 fontsize=8, color="#8b949e", va="bottom")

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def make_firms_folium_map(
    gdf: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
    output_path=None,
):
    """
    Interactive HTML map of FIRMS fire detections using folium.
    No Google Earth Engine required.

    Points are colored by FRP (fire intensity) if available, otherwise flat orange.
    Large datasets (>3,000 points) are sub-sampled for browser performance; the
    full count is noted in the map title.

    Returns:
        folium.Map object.
    """
    import folium
    from folium.plugins import MiniMap

    center_lat = (bbox[1] + bbox[3]) / 2
    center_lon = (bbox[0] + bbox[2]) / 2
    total_count = len(gdf)

    # Sub-sample for browser performance if needed
    MAX_POINTS = 3000
    if total_count > MAX_POINTS:
        plot_gdf = gdf.sample(MAX_POINTS, random_state=42)
        sample_note = f" (displaying {MAX_POINTS:,} of {total_count:,})"
    else:
        plot_gdf = gdf
        sample_note = ""

    # FRP color scale
    has_frp = "frp" in plot_gdf.columns and plot_gdf["frp"].notna().any()
    if has_frp:
        frp_vals = plot_gdf["frp"].fillna(0)
        frp_max = float(frp_vals.quantile(0.95))  # use 95th percentile to avoid outlier stretch

    def frp_to_color(frp_val):
        """Map FRP value to a hex color (yellow → orange → red)."""
        if frp_max <= 0 or frp_val is None:
            return "#ff6b35"
        ratio = min(1.0, float(frp_val) / frp_max)
        # Interpolate: yellow (#ffff00) → orange (#ff6600) → red (#ff0000)
        if ratio < 0.5:
            r = 255
            g = int(255 - ratio * 2 * 255)
            b = 0
        else:
            r = 255
            g = 0
            b = 0
        return f"#{r:02x}{g:02x}{b:02x}"

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=8,
        tiles="CartoDB dark_matter",
    )

    # Add satellite imagery toggle
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery",
        overlay=False,
    ).add_to(m)

    # Add study area bounding box
    folium.Rectangle(
        bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
        color="#ffffff",
        weight=1,
        fill=False,
        dash_array="6 4",
        tooltip="Study area bounding box",
    ).add_to(m)

    # Add fire detection points
    fg = folium.FeatureGroup(name=f"FIRMS Fire Detections{sample_note}")
    for _, row in plot_gdf.iterrows():
        lon = row.geometry.x
        lat = row.geometry.y
        color = frp_to_color(row.get("frp")) if has_frp else "#ff6b35"

        # Build popup text
        popup_lines = [f"<b>Date:</b> {row['acq_date'].strftime('%Y-%m-%d') if pd.notna(row.get('acq_date')) else 'N/A'}"]
        if "satellite" in row and pd.notna(row.get("satellite")):
            popup_lines.append(f"<b>Satellite:</b> {row['satellite']}")
        if "frp" in row and pd.notna(row.get("frp")):
            popup_lines.append(f"<b>FRP:</b> {row['frp']:.1f} MW")
        if "brightness" in row and pd.notna(row.get("brightness")):
            popup_lines.append(f"<b>Brightness:</b> {row['brightness']:.1f} K")
        if "confidence" in row and pd.notna(row.get("confidence")):
            popup_lines.append(f"<b>Confidence:</b> {row['confidence']}")

        folium.CircleMarker(
            location=[lat, lon],
            radius=3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            weight=0.3,
            popup=folium.Popup("<br>".join(popup_lines), max_width=200),
        ).add_to(fg)
    fg.add_to(m)

    # Legend
    date_range = ""
    if "acq_date" in gdf.columns:
        d_min = gdf["acq_date"].min().strftime("%Y-%m-%d")
        d_max = gdf["acq_date"].max().strftime("%Y-%m-%d")
        date_range = f"<br><small>{d_min} – {d_max}</small>"

    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                background:#161b22;padding:12px 16px;border-radius:8px;
                border:1px solid #30363d;color:#e6edf3;font-family:sans-serif;
                font-size:12px;line-height:1.6;">
      <b>NASA FIRMS Active Fire Detections</b>{date_range}<br>
      {total_count:,} total detections{sample_note}<br>
      {"<span style='color:#ffff00'>■</span> Low FRP &nbsp;"
       "<span style='color:#ff6600'>■</span> Medium FRP &nbsp;"
       "<span style='color:#ff0000'>■</span> High FRP" if has_frp else
       "<span style='color:#ff6b35'>●</span> Detection"}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    MiniMap(toggle_display=True).add_to(m)
    folium.LayerControl().add_to(m)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        m.save(str(output_path))
        print(f"Saved: {output_path}")

    return m


# ════════════════════════════════════════════════════════════════════════════
# OPTIONAL GEE EXTENSION — NDVI figures (require Google Earth Engine)
# Not imported in the primary notebook workflow.
# ════════════════════════════════════════════════════════════════════════════

def plot_ndvi_before_after_bar(
    pre_mean: float,
    post_mean: float,
    pre_label: str = "Pre-Fire NDVI",
    post_label: str = "Post-Fire NDVI",
    output_path=None,
) -> plt.Figure:
    """Bar chart comparing mean pre-fire and post-fire NDVI. (GEE extension)"""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0d1117")
    colors = ["#2ea043", "#f85149"]
    bars = ax.bar([pre_label, post_label], [pre_mean, post_mean],
                  color=colors, width=0.5, alpha=0.85)

    for bar, val in zip(bars, [pre_mean, post_mean]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    change = post_mean - pre_mean
    pct_change = (change / abs(pre_mean)) * 100 if pre_mean != 0 else 0
    change_color = "#f85149" if change < 0 else "#2ea043"

    ax.set_title("Mean NDVI: Pre-Fire vs. Post-Fire", fontsize=14,
                 fontweight="bold", color="#e6edf3", pad=12)
    ax.set_ylabel("Mean NDVI", fontsize=11)
    ax.set_ylim(0, max(pre_mean, post_mean) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    ax.text(0.98, 0.95, f"Δ NDVI: {change:+.4f} ({pct_change:+.1f}%)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=11, color=change_color, fontweight="bold")
    ax.text(0.02, 0.02, "Source: MODIS MOD13Q1 via Google Earth Engine",
            transform=ax.transAxes, fontsize=8, color="#8b949e")

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def plot_ndvi_change_distribution(
    change_values: list[float],
    output_path=None,
) -> plt.Figure:
    """Histogram of NDVI change values across study area. (GEE extension)"""
    vals = np.array([v for v in change_values if v is not None and not np.isnan(v)])

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0d1117")
    neg_vals = vals[vals < 0]
    pos_vals = vals[vals >= 0]
    bins = np.linspace(vals.min(), vals.max(), 50)

    ax.hist(neg_vals, bins=bins, color="#f85149", alpha=0.75, label="NDVI Decrease")
    ax.hist(pos_vals, bins=bins, color="#2ea043", alpha=0.75, label="NDVI Increase")
    ax.axvline(0, color="#e6edf3", linewidth=1.5, linestyle="--", alpha=0.7)
    ax.axvline(np.mean(vals), color="#ffa657", linewidth=1.5,
               label=f"Mean change: {np.mean(vals):.4f}")

    ax.set_xlabel("NDVI Change (Post − Pre)", fontsize=11)
    ax.set_ylabel("Pixel Count (sampled)", fontsize=11)
    ax.set_title("Distribution of NDVI Change Across Study Area", fontsize=14,
                 fontweight="bold", color="#e6edf3", pad=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    pct_decrease = (len(neg_vals) / len(vals)) * 100
    ax.text(0.98, 0.95, f"{pct_decrease:.1f}% of pixels show NDVI decrease",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#8b949e")
    ax.text(0.02, 0.02, "Source: MODIS MOD13Q1 via Google Earth Engine",
            transform=ax.transAxes, fontsize=8, color="#8b949e")

    plt.tight_layout()
    _save(fig, output_path)
    return fig


def make_firms_geemap(
    gdf: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
    output_path=None,
):
    """
    Interactive geemap Map with FIRMS detections. (GEE extension variant)
    For the primary workflow, use make_firms_folium_map instead.
    """
    import geemap

    center_lat = (bbox[1] + bbox[3]) / 2
    center_lon = (bbox[0] + bbox[2]) / 2

    m = geemap.Map(center=[center_lat, center_lon], zoom=8)
    m.add_basemap("Esri.WorldImagery")
    m.add_gdf(gdf, layer_name="FIRMS Fire Detections", style={
        "color": "#ff6b35", "fillColor": "#ff6b35",
        "fillOpacity": 0.7, "radius": 4,
    })
    m.add_layer_control()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        m.to_html(str(output_path))
        print(f"Saved: {output_path}")
    return m


def make_ndvi_geemap(
    pre_image, post_image, change_image, geometry,
    bbox: tuple[float, float, float, float],
    output_paths: dict | None = None,
):
    """
    Interactive geemap Maps for pre/post NDVI and change. (GEE extension)
    Returns dict of geemap.Map objects.
    """
    import geemap

    center_lat = (bbox[1] + bbox[3]) / 2
    center_lon = (bbox[0] + bbox[2]) / 2
    zoom = 8

    ndvi_vis = {
        "min": 0.0, "max": 0.8,
        "palette": ["#d73027", "#fc8d59", "#fee08b", "#d9ef8b", "#91cf60", "#1a9850"],
    }
    change_vis = {
        "min": -0.4, "max": 0.4,
        "palette": ["#d73027", "#f46d43", "#fdae61", "#ffffff", "#a6d96a", "#1a9850"],
    }

    maps = {}
    configs = [
        ("pre",      pre_image,    ndvi_vis,    "Pre-Fire NDVI"),
        ("post",     post_image,   ndvi_vis,    "Post-Fire NDVI"),
        ("change",   change_image, change_vis,  "NDVI Change (Post − Pre)"),
    ]
    for key, img, vis, name in configs:
        m = geemap.Map(center=[center_lat, center_lon], zoom=zoom)
        m.add_basemap("Esri.WorldImagery")
        m.addLayer(img, vis, name)
        m.add_colorbar(vis, label=name, layer_name=name)
        m.add_layer_control()
        maps[key] = m

    # Combined map
    m_comb = geemap.Map(center=[center_lat, center_lon], zoom=zoom)
    m_comb.add_basemap("Esri.WorldImagery")
    m_comb.addLayer(pre_image, ndvi_vis, "Pre-Fire NDVI")
    m_comb.addLayer(post_image, ndvi_vis, "Post-Fire NDVI")
    m_comb.addLayer(change_image, change_vis, "NDVI Change")
    m_comb.add_colorbar(change_vis, label="NDVI Change", layer_name="NDVI Change")
    m_comb.add_layer_control()
    maps["combined"] = m_comb

    if output_paths:
        for key, path in output_paths.items():
            if path and key in maps:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                maps[key].to_html(str(path))
                print(f"Saved: {path}")

    return maps

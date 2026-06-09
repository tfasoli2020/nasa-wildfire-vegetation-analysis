"""
gee_ndvi.py

Google Earth Engine MODIS NDVI analysis functions.
Uses the MOD13Q1 product (Terra MODIS, 250m, 16-day composites).

MODIS MOD13Q1 documentation:
https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1

NDVI scale factor: MOD13Q1 NDVI values are stored as integers × 10,000.
Multiply by 0.0001 to get true NDVI values in the range [-1, 1].
"""

import ee
import geemap


def initialize_earth_engine(project: str | None = None) -> None:
    """
    Authenticate and initialize Google Earth Engine.

    On first use, this will open a browser window for OAuth authentication.
    Subsequent runs use the cached credentials.

    Args:
        project: Optional GEE project ID. If None, uses the default authenticated project.
    """
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        print("Earth Engine initialized successfully.")
    except Exception:
        print("Earth Engine not authenticated. Starting authentication flow...")
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        print("Earth Engine initialized successfully.")


def bbox_to_ee_geometry(bbox: tuple[float, float, float, float]) -> ee.Geometry:
    """
    Convert a bounding box tuple to an Earth Engine Geometry.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat) in WGS84.

    Returns:
        ee.Geometry.Rectangle
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])


def load_modis_ndvi(
    geometry: ee.Geometry,
    start_date: str,
    end_date: str,
    collection: str = "MODIS/061/MOD13Q1",
) -> ee.ImageCollection:
    """
    Load and filter the MODIS NDVI image collection for a given area and date range.

    MOD13Q1 provides 16-day NDVI composites at 250m resolution.
    The NDVI band ('NDVI') must be scaled by 0.0001 to get true NDVI values.

    Args:
        geometry: Earth Engine geometry defining the study area.
        start_date: Start date 'YYYY-MM-DD'.
        end_date: End date 'YYYY-MM-DD'.
        collection: Earth Engine collection ID.

    Returns:
        Filtered and scaled ee.ImageCollection with NDVI values in [-1, 1].
    """
    collection = (
        ee.ImageCollection(collection)
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
        .select("NDVI")
        .map(lambda img: img.multiply(0.0001).copyProperties(img, img.propertyNames()))
    )

    count = collection.size().getInfo()
    print(f"MODIS NDVI images found ({start_date} to {end_date}): {count}")
    return collection


def get_ndvi_composite(
    collection: ee.ImageCollection,
    geometry: ee.Geometry,
    method: str = "median",
) -> ee.Image:
    """
    Compute a single NDVI composite image from an ImageCollection.

    Args:
        collection: Filtered MODIS NDVI ImageCollection (already scaled).
        geometry: Study area geometry for clipping.
        method: 'median' or 'mean'.

    Returns:
        Clipped composite ee.Image.
    """
    if method == "mean":
        composite = collection.mean()
    else:
        composite = collection.median()

    return composite.clip(geometry)


def compute_ndvi_change(
    pre_fire: ee.Image, post_fire: ee.Image
) -> ee.Image:
    """
    Compute NDVI change as (post_fire_NDVI - pre_fire_NDVI).

    Positive values indicate vegetation recovery or greenup.
    Negative values indicate vegetation loss or stress.

    Args:
        pre_fire: Pre-fire NDVI composite image.
        post_fire: Post-fire NDVI composite image.

    Returns:
        NDVI change image.
    """
    return post_fire.subtract(pre_fire).rename("NDVI_change")


def get_ndvi_statistics(
    image: ee.Image,
    geometry: ee.Geometry,
    scale: int = 500,
    label: str = "",
) -> dict:
    """
    Compute summary statistics for an NDVI image over a study area.

    Args:
        image: NDVI ee.Image (values in [-1, 1] range).
        geometry: Study area geometry.
        scale: Spatial scale in meters for reduction. 500m is appropriate for MODIS.
        label: Label for print output.

    Returns:
        Dictionary with mean, min, max, std statistics.
    """
    stats = image.reduceRegion(
        reducer=ee.Reducer.mean()
            .combine(ee.Reducer.min(), sharedInputs=True)
            .combine(ee.Reducer.max(), sharedInputs=True)
            .combine(ee.Reducer.stdDev(), sharedInputs=True),
        geometry=geometry,
        scale=scale,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()

    if label:
        print(f"\nNDVI Statistics — {label}")
        for k, v in stats.items():
            if v is not None:
                print(f"  {k}: {v:.4f}")

    return stats


def sample_ndvi_profile(
    pre_image: ee.Image,
    post_image: ee.Image,
    change_image: ee.Image,
    geometry: ee.Geometry,
    scale: int = 500,
    num_pixels: int = 500,
) -> dict:
    """
    Sample NDVI values across the study area for use in matplotlib charts.

    Because geemap static exports can be unreliable in non-interactive environments,
    this function samples pixel values as a fallback for generating matplotlib figures.

    Args:
        pre_image: Pre-fire NDVI image.
        post_image: Post-fire NDVI image.
        change_image: NDVI change image.
        geometry: Study area geometry.
        scale: Sampling scale in meters.
        num_pixels: Number of pixels to sample.

    Returns:
        Dictionary with 'pre', 'post', and 'change' value lists.
    """
    combined = pre_image.rename("pre").addBands(
        post_image.rename("post")
    ).addBands(
        change_image.rename("change")
    )

    sample = combined.sample(
        region=geometry,
        scale=scale,
        numPixels=num_pixels,
        seed=42,
        geometries=False,
    )

    features = sample.getInfo()["features"]
    pre_vals = [f["properties"]["pre"] for f in features if f["properties"].get("pre") is not None]
    post_vals = [f["properties"]["post"] for f in features if f["properties"].get("post") is not None]
    change_vals = [f["properties"]["change"] for f in features if f["properties"].get("change") is not None]

    return {"pre": pre_vals, "post": post_vals, "change": change_vals}

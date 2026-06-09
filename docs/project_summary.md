# Project Summary: NASA FIRMS Wildfire Activity Analysis — Dixie Fire Case Study

---

## One-Paragraph Project Summary

This project builds a Python-based wildfire activity analysis workflow using NASA FIRMS (Fire Information for Resource Management System) active fire detection data, applied to the 2021 Dixie Fire in Northern California — the largest single wildfire in California history. Using only a downloaded FIRMS CSV and standard Python geospatial tools (pandas, GeoPandas, matplotlib, folium), the project loads and filters thousands of satellite fire detections, analyzes their spatial and temporal distribution, examines detection confidence and fire intensity metrics (FRP and brightness temperature), and generates interactive maps, time series charts, and summary statistics. The primary workflow requires no Google Earth Engine or Google Cloud account. An optional extension adds MODIS NDVI vegetation analysis for users with Earth Engine access. The project demonstrates how satellite-based Earth observation data can be processed with standard Python tools to characterize real wildfire events — and documents what FIRMS data can and cannot measure.

---

## Resume-Ready Bullets

**NASA FIRMS Wildfire Activity Analysis — Dixie Fire Case Study** | June 2026

- Built a Python-based geospatial analysis project using NASA FIRMS active fire detection data to analyze the spatial and temporal progression of the 2021 Dixie Fire — the largest single wildfire in California history.
- Processed satellite-derived wildfire observations using pandas, GeoPandas, and folium-based mapping, generating fire detection maps, daily activity trends, confidence summaries, brightness temperature analysis, and Fire Radiative Power visualizations.
- Documented limitations of active fire detection data while connecting the workflow to NASA Earth observation applications in wildland fire monitoring, disasters, and environmental analysis.

---

## NASA EarthRISE Application Paragraph

As I prepared to apply for NASA EarthRISE, I wanted to connect my background in AI, cybersecurity, and Python-based data analysis with NASA Earth science applications. To do that, I built a focused Earth observation project using NASA FIRMS active fire detections to analyze the spatial and temporal progression of the 2021 Dixie Fire. The project helped me gain practical experience with satellite-derived fire monitoring data, geospatial analysis workflows, and the real-world limitations of active fire detection systems — while showing how my technical background can support applied Earth science research.

I chose to build this around real, downloadable NASA Earthdata rather than requiring cloud infrastructure, so the project is fully reproducible without a Google Cloud account. An optional extension adds MODIS NDVI vegetation analysis via Google Earth Engine, demonstrating that the framework is extensible toward more advanced Earth observation workflows when resources allow.

This project connects directly to NASA EarthRISE themes of disasters, wildland fire, ecological conservation, and environmental monitoring. I am not claiming to be a remote sensing expert. I am showing that I can intentionally learn and apply NASA Earthdata systems, understand what the data does and does not measure, and build reproducible pipelines around real satellite observations.

---

## Interview Explanation (2–3 Minute Version)

> "I built this project to prepare for NASA EarthRISE and to turn a previous wildfire visualization on my resume into something with real Earth observation depth.
>
> The core of the project is NASA FIRMS — the Fire Information for Resource Management System. It provides satellite fire detections from VIIRS and MODIS instruments; the data used in this project comes from VIIRS S-NPP, updated in near-real-time. I used the archive download for the 2021 Dixie Fire season, which was the largest single wildfire in California history, because it produces a clear, well-documented fire detection signal over a 104-day period.
>
> I processed those detections using Python — GeoPandas for geospatial handling, pandas for time series analysis, matplotlib for charts, and folium for the interactive map. The workflow generates: a spatial map of all fire detections colored by Fire Radiative Power, a time series showing when detection peaks occurred, a confidence breakdown showing how reliable the detections were, and a brightness temperature distribution showing the range of fire intensity across the season.
>
> I also documented the limitations carefully. FIRMS detections are not burned area measurements. They show where fire was actively sensed at the time of satellite overpass. Cloud cover causes missed detections. A single large fire generates many overlapping detections per day. Those caveats matter for interpretation.
>
> The project doesn't require Google Earth Engine — everything runs from a downloaded CSV. I did build an optional extension that adds MODIS NDVI vegetation analysis for users with Earth Engine access, but the primary analysis stands on its own with just standard Python tools and real NASA data."

---

## Technical Skills Demonstrated

| Skill Area | Specific Demonstrations |
|-----------|------------------------|
| **Python data engineering** | CSV/API dual-mode loading, column normalization, datetime parsing, modular `src/` package |
| **Geospatial Python** | GeoPandas GeoDataFrames, Shapely bounding boxes, point geometry, CRS handling |
| **Data visualization** | matplotlib static figures (dark theme), folium interactive HTML maps with popups and layer control |
| **Satellite data literacy** | FIRMS product understanding, FRP interpretation, brightness temperature, confidence thresholds |
| **API integration** | NASA FIRMS Web Fire Mapper API, `.env` credential management |
| **Scientific communication** | Limitations documentation, caveats framed clearly, methodology transparency |
| **Reproducibility** | Clear directory structure, `.gitignore` for data hygiene, `requirements.txt`, step-by-step setup |

---

## Connections to NASA EarthRISE Research Areas

| EarthRISE Theme | Project Connection |
|----------------|-------------------|
| **Disasters** | Wildfire is a primary NASA disaster monitoring domain; FIRMS is a core operational disaster tool |
| **Wildland Fire** | Direct application: active fire detection analysis, fire season characterization, intensity metrics |
| **Ecological Conservation** | Fire detection data is a precursor to vegetation impact and recovery analysis |
| **Environmental Monitoring** | Long-duration (104-day) fire season analysis demonstrates sustained environmental event monitoring |
| **Earth Observation Systems** | Used NASA FIRMS and VIIRS S-NPP for the primary workflow; MODIS MOD13Q1 used in the optional GEE extension |

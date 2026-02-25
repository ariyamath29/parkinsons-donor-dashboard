#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit Map Page for Parkinson's Foundation Donor & Wealth Intelligence

This module implements ONLY the Map page described in the specification.
It provides:
- A primary interactive map (PyDeck) with multi-level geographic views
  (Country / State / County / ZIP).
- ZIP-level visualization using a shapefile (via GeoPandas) when available.
- Real-time aggregated metrics based on the current view.
- Placeholder UI sections for filters and search (not yet wired).
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import geopandas as gpd
    import pydeck as pdk
except ImportError:
    gpd = None
    pdk = None


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
ZIP_SHAPEFILE_PATH = BASE_DIR / "tl_2025_us_zcta520" / "tl_2025_us_zcta520.shp"


# Column names expected in the donation and wealth datasets.
DONATION_ZIP_COL = "ZIP Code"
DONATION_AMOUNT_COL = "Gift Amount"
DONATION_ID_COL = "Constituent ID"
DONATION_DATE_COL = "Gift Date"
DONATION_STATE_COL = "State"
DONATION_COUNTY_COL = "County"

WEALTH_ZIP_COL = "ZIP Code"
WEALTH_METRIC_COL = "Wealth Metric"

# Column names expected in the shapefile for joins / aggregation.
SHAPE_ZIP_COL = "ZIP"
SHAPE_STATE_COL = "STATE"
SHAPE_COUNTY_COL = "COUNTY"
POSSIBLE_SHAPE_ZIP_COLS = ["ZCTA5CE20", "ZCTA5CE10", "ZCTA5CE", "ZIP", "ZCTA5"]




# Data loading and preparation

@st.cache_data(show_spinner=False)
def load_shapefile(path: str) -> Optional["gpd.GeoDataFrame"]:
    if gpd is None:
        st.warning("GeoPandas is not installed; ZIP-level polygons will be unavailable.")
        return None
    try:
        gdf = gpd.read_file(path)
    except Exception as exc:
        st.error(f"Unable to load ZIP shapefile from '{path}': {exc}")
        return None

    try:
        gdf = gdf.to_crs(epsg=4326)
    except Exception:
        pass

    raw_zip_col: Optional[str] = None
    for col in POSSIBLE_SHAPE_ZIP_COLS:
        if col in gdf.columns:
            raw_zip_col = col
            break

    if raw_zip_col is None:
        st.error(
            "Could not find a ZIP/ZCTA column in shapefile. "
            f"Available columns: {list(gdf.columns)}"
        )
        return None

    gdf[SHAPE_ZIP_COL] = gdf[raw_zip_col].astype(str).str.zfill(5)
    return gdf


@st.cache_data(show_spinner=False)
def load_donation_data(upload: Optional[st.runtime.uploaded_file_manager.UploadedFile]) -> pd.DataFrame:
    if upload is None:
        # fake data to make the app runnable
        data = {
            DONATION_ID_COL: [1, 2, 3, 4],
            DONATION_AMOUNT_COL: [100, 250, 50, 500],
            DONATION_DATE_COL: pd.to_datetime(["2025-01-01", "2025-02-10", "2025-03-05", "2025-04-20"]),
            DONATION_ZIP_COL: ["10001", "10001", "33101", "33101"],
            DONATION_STATE_COL: ["NY", "NY", "FL", "FL"],
            DONATION_COUNTY_COL: ["New York", "New York", "Miami-Dade", "Miami-Dade"],
        }
        return pd.DataFrame(data)

    df = pd.read_csv(upload)
    if DONATION_DATE_COL in df.columns:
        df[DONATION_DATE_COL] = pd.to_datetime(df[DONATION_DATE_COL], errors="coerce")
    if DONATION_ZIP_COL in df.columns:
        df[DONATION_ZIP_COL] = df[DONATION_ZIP_COL].astype(str).str.zfill(5)
    return df


@st.cache_data(show_spinner=False)
def load_wealth_data(upload: Optional[st.runtime.uploaded_file_manager.UploadedFile]) -> pd.DataFrame:
    if upload is None:
        # fake data
        data = {
            WEALTH_ZIP_COL: ["10001", "33101"],
            WEALTH_METRIC_COL: [0.85, 0.60],  
        }
        return pd.DataFrame(data)

    df = pd.read_csv(upload)
    if WEALTH_ZIP_COL in df.columns:
        df[WEALTH_ZIP_COL] = df[WEALTH_ZIP_COL].astype(str).str.zfill(5)
    return df


def compute_zip_metrics(donations: pd.DataFrame, wealth: pd.DataFrame) -> pd.DataFrame:
    donations = donations.copy()
    wealth = wealth.copy()

    donations[DONATION_ZIP_COL] = donations[DONATION_ZIP_COL].astype(str).str.zfill(5)
    wealth[WEALTH_ZIP_COL] = wealth[WEALTH_ZIP_COL].astype(str).str.zfill(5)

    agg = (
        donations.groupby(DONATION_ZIP_COL)
        .agg(
            total_donations=(DONATION_AMOUNT_COL, "sum"),
            donor_count=(DONATION_ID_COL, "nunique"),
            avg_gift=(DONATION_AMOUNT_COL, "mean"),
        )
        .reset_index()
        .rename(columns={DONATION_ZIP_COL: "ZIP"})
    )

    merged = agg.merge(
        wealth.rename(columns={WEALTH_ZIP_COL: "ZIP", WEALTH_METRIC_COL: "wealth_metric"}),
        on="ZIP",
        how="left",
    )

    # Strategic region score thing
    if not merged.empty:
        wealth_rank = merged["wealth_metric"].rank(pct=True, method="average")
        donation_rank = merged["total_donations"].rank(pct=True, method="average")
        merged["strategic_score"] = wealth_rank - donation_rank
        merged["is_strategic"] = (wealth_rank > 0.7) & (donation_rank < 0.4)
    else:
        merged["strategic_score"] = np.nan
        merged["is_strategic"] = False

    return merged


def aggregate_by_level(zip_metrics: pd.DataFrame, level: str, donations: pd.DataFrame) -> pd.DataFrame:
    # Attach state/county for aggregation using the donations table.
    lookup_cols = [DONATION_ZIP_COL, DONATION_STATE_COL, DONATION_COUNTY_COL]
    available = [c for c in lookup_cols if c in donations.columns]
    if len(available) < 2:
        return zip_metrics

    geo_lookup = (
        donations[available]
        .drop_duplicates(subset=[DONATION_ZIP_COL])
        .rename(columns={DONATION_ZIP_COL: "ZIP"})
    )

    merged = zip_metrics.merge(geo_lookup, on="ZIP", how="left")

    if level == "State":
        group_cols = [DONATION_STATE_COL]
    elif level == "County":
        group_cols = [DONATION_STATE_COL, DONATION_COUNTY_COL]
    else:
        return merged

    grouped = (
        merged.groupby(group_cols, dropna=False)
        .agg(
            total_donations=("total_donations", "sum"),
            donor_count=("donor_count", "sum"),
            avg_gift=("avg_gift", "mean"),
            wealth_metric=("wealth_metric", "mean"),
            strategic_score=("strategic_score", "mean"),
        )
        .reset_index()
    )
    return grouped


def compute_summary_metrics(df: pd.DataFrame) -> Tuple[float, int, float, float]:
    if df.empty:
        return 0.0, 0, 0.0, 0.0
    total_donations = float(df["total_donations"].sum())
    donor_count = int(df["donor_count"].sum()) if "donor_count" in df.columns else 0
    avg_gift = float(df["avg_gift"].mean()) if "avg_gift" in df.columns else 0.0
    strategic_score = float(df["strategic_score"].mean()) if "strategic_score" in df.columns else 0.0
    return total_donations, donor_count, avg_gift, strategic_score


# ---------------------------------------------------------------------------
# Map rendering helpers
# ---------------------------------------------------------------------------

def build_zip_geojson(zip_shapes: "gpd.GeoDataFrame", zip_metrics: pd.DataFrame, metric: str) -> Optional[dict]:
    if zip_shapes is None or zip_metrics.empty:
        return None

    gdf = zip_shapes.merge(
        zip_metrics,
        left_on=SHAPE_ZIP_COL,
        right_on="ZIP",
        how="left",
    )

    if metric not in gdf.columns:
        return None
    values = gdf[metric].fillna(0.0)
    vmin, vmax = float(values.min()), float(values.max())
    if vmax == vmin:
        vmax = vmin + 1.0

    def to_color(v: float) -> list[int]:
        # Robustly handle None / NaN by mapping them to the minimum value.
        if v is None:
            v = vmin
        try:
            v_float = float(v)
        except (TypeError, ValueError):
            v_float = vmin
        ratio = (v_float - vmin) / (vmax - vmin)
        ratio = max(0.0, min(1.0, ratio))
        # Red-yellow-green scale (high = green)
        r = int(255 * (1.0 - ratio))
        g = int(255 * ratio)
        b = 80
        return [r, g, b, 150]

    gdf["fill_color"] = values.apply(to_color)
    geojson_dict = json.loads(gdf.to_json())
    for feature in geojson_dict.get("features", []):
        props = feature.get("properties", {})
        val = props.get(metric, 0.0)
        feature.setdefault("properties", {})
        feature["properties"]["fill_color"] = to_color(val)
    return geojson_dict


def render_map(zip_shapes: Optional["gpd.GeoDataFrame"], zip_metrics: pd.DataFrame, view_level: str, metric: str) -> None:
    """Temporary demo map with fake state / county data for New York.

    - Country / ZIP: simple basemap with a single point at the US center.
    - State: one marker representing New York State with a fake value.
    - County: multiple markers for selected NY counties with fake values.
    """
    if pdk is None:
        st.info("Install `pydeck` to enable the interactive map visualization.")
        return

    zoom_by_level = {
        "Country": 3,
        "State": 4.5,
        "County": 6.0,
        "ZIP": 7.5,
    }

    # Default center on the continental US.
    center_lat, center_lon = 37.5, -96.0

    # Data + center for different view levels.
    if view_level == "State":
        # Single point roughly at the center of New York State.
        data = pd.DataFrame(
            {
                "name": ["New York State"],
                "lat": [42.9],
                "lon": [-75.0],
                "value": [np.random.randint(100, 1000)],
                "level": ["State"],
            }
        )
        center_lat, center_lon = 42.9, -75.0
    elif view_level == "County":
        counties = [
            ("Albany County", 42.6526, -73.7562),
            ("Kings County", 40.6782, -73.9442),
            ("Queens County", 40.7282, -73.7949),
            ("New York County", 40.7831, -73.9712),
            ("Bronx County", 40.8448, -73.8648),
            ("Erie County", 42.8864, -78.8784),
            ("Monroe County", 43.1566, -77.6088),
            ("Onondaga County", 43.0481, -76.1474),
        ]
        data = pd.DataFrame(
            {
                "name": [c[0] for c in counties],
                "lat": [c[1] for c in counties],
                "lon": [c[2] for c in counties],
                "value": list(np.random.randint(50, 500, size=len(counties))),
                "level": ["County"] * len(counties),
            }
        )
        # Rough center of New York State.
        center_lat, center_lon = 42.9, -75.0
    else:
        # Country / ZIP or anything else: simple placeholder at US center.
        data = pd.DataFrame(
            {
                "name": ["USA"],
                "lat": [center_lat],
                "lon": [center_lon],
                "value": [0],
                "level": ["Country"],
            }
        )

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom_by_level.get(view_level, 4.5),
        pitch=0,
    )

    base_layer = pdk.Layer(
        "ScatterplotLayer",
        data=data,
        get_position="[lon, lat]",
        get_radius=250000 if view_level in {"Country", "State"} else 80000,
        get_fill_color=[0, 128, 255, 180],
        pickable=True,
    )

    tooltip = {
        "html": "<b>{name}</b><br/>Level: {level}<br/>Value: {value}",
        "style": {"backgroundColor": "steelblue", "color": "white"},
    }

    deck = pdk.Deck(
        layers=[base_layer],
        initial_view_state=view_state,
        map_provider="carto",
        map_style="light",
        tooltip=tooltip,
    )

    st.pydeck_chart(deck)


# Map Page only


def main() -> None:
    st.set_page_config(page_title="Donor & Wealth Map", layout="wide")

    st.title("Parkinson's Foundation – Donor & Wealth Interactive Map")
    st.caption("Map page only – filters and second tab are placeholders for future implementation.")

    # Sidebar for data upload and filter placeholders
    st.sidebar.header("Data Sources")
    donation_file = st.sidebar.file_uploader("Donation data (CSV)", type=["csv"], key="donation_csv")
    wealth_file = st.sidebar.file_uploader("Wealth data (CSV)", type=["csv"], key="wealth_csv")

    st.sidebar.markdown("---")
    st.sidebar.header("Location Filters (placeholder)")
    with st.sidebar.expander("Location Filters", expanded=True):
        st.selectbox("State", options=[], index=None, placeholder="Select state (coming soon)", disabled=True)
        st.selectbox("County", options=[], index=None, placeholder="Select county (coming soon)", disabled=True)
        st.selectbox("Chapter / Region", options=[], index=None, placeholder="Select region (coming soon)", disabled=True)
        st.text_input("ZIP search", placeholder="Enter ZIP (coming soon)", disabled=True)
        st.checkbox("Highlight Strategic Regions", value=False, disabled=True)

    st.sidebar.header("Donation Filters (placeholder)")
    with st.sidebar.expander("Donation Filters"):
        st.number_input("Minimum gift amount", min_value=0.0, disabled=True)
        st.selectbox(
            "Donation category preset",
            options=["≥ 100", "≥ 1,000", "≥ 10,000"],
            index=0,
            disabled=True,
        )
        st.slider("Custom range selector", 0, 10000, (0, 10000), disabled=True)

    st.sidebar.header("Time Filters (placeholder)")
    with st.sidebar.expander("Time Filters"):
        st.selectbox("Year", options=[], index=None, placeholder="Year (coming soon)", disabled=True)
        st.selectbox("Month", options=[], index=None, placeholder="Month (coming soon)", disabled=True)
        st.date_input("Date range", disabled=True)

    st.sidebar.header("Event-Based Filter (placeholder)")
    with st.sidebar.expander("Event-Based"):
        st.date_input("Event date", disabled=True)
        st.text_input("Event location", disabled=True)
        st.slider("Before/after window (days)", 0, 90, 30, disabled=True)

    # Main layout
    col_map, col_side = st.columns([3, 1])

    with col_side:
        st.subheader("Search (placeholder)")
        st.text_input("Search by ZIP", disabled=True)
        st.text_input("Search by State", disabled=True)
        st.text_input("Search by County", disabled=True)

        st.markdown("---")
        st.subheader("View Settings")
        view_level = st.radio(
            "Geographic Level",
            options=["Country", "State", "County", "ZIP"],
            index=1,
            help="Controls zoom and aggregation level for the map.",
        )
        metric = st.selectbox(
            "Metric to visualize",
            options=["total_donations", "wealth_metric", "strategic_score"],
            index=0,
        )

    with col_map:
        st.subheader("Interactive Map")

        donations = load_donation_data(donation_file)
        wealth = load_wealth_data(wealth_file)
        zip_metrics = compute_zip_metrics(donations, wealth)

        zip_shapes = load_shapefile(str(ZIP_SHAPEFILE_PATH))

        # Aggregate by level for summary stats (map polygons remain ZIP-based for now).
        if view_level in {"State", "County"}:
            agg_df = aggregate_by_level(zip_metrics, view_level, donations)
        else:
            agg_df = zip_metrics

        total_donations, donor_count, avg_gift, strategic_score = compute_summary_metrics(zip_metrics)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Donations", f"${total_donations:,.0f}")
        m2.metric("Number of Donors", f"{donor_count:,}")
        m3.metric("Average Gift", f"${avg_gift:,.0f}")
        m4.metric("Strategic Score", f"{strategic_score:.2f}")

        render_map(zip_shapes, zip_metrics, view_level, metric)

        with st.expander("Current Aggregated Data (preview)"):
            st.dataframe(agg_df)

    st.markdown("---")
    st.caption(
        "Note: Non-U.S. records are expected to be excluded from the map upstream. "
        "Wealth datasets can be updated by uploading new CSV files without changing this map logic."
    )


if __name__ == "__main__":
    main()

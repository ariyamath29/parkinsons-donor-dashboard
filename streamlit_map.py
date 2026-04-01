#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Donor & Wealth Geographic Intelligence Application
Map Page – Streamlit Implementation
"""

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Donor Geographic Intelligence",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 16px 20px;
        border-left: 4px solid #2563eb;
        margin-bottom: 8px;
    }
    .metric-label { font-size: 12px; color: #6b7280; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 24px; font-weight: 700; color: #111827; margin-top: 2px; }
    .placeholder-badge {
        background: #fef3c7; color: #92400e;
        font-size: 10px; font-weight: 700;
        padding: 2px 6px; border-radius: 4px;
        text-transform: uppercase; letter-spacing: 0.05em;
    }
    .section-header {
        font-size: 11px; font-weight: 700; color: #6b7280;
        text-transform: uppercase; letter-spacing: 0.08em;
        margin: 16px 0 6px 0;
    }
    [data-testid="stSidebar"] { background: #1e293b; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stMultiSelect label { color: #94a3b8 !important; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
ZIP_SHP_PATH   = r"C:\Users\ariya\ParkinsonHM\ParkinsonsPT2\zipcode_data\tl_2025_us_zcta520.shp"
COUNTY_SHP_PATH = r"C:\Users\ariya\ParkinsonHM\ParkinsonsPT2\county_data\tl_2025_us_county.shp"
STATE_FIPS = {
    "01":"Alabama","02":"Alaska","04":"Arizona","05":"Arkansas","06":"California",
    "08":"Colorado","09":"Connecticut","10":"Delaware","11":"District of Columbia",
    "12":"Florida","13":"Georgia","15":"Hawaii","16":"Idaho","17":"Illinois",
    "18":"Indiana","19":"Iowa","20":"Kansas","21":"Kentucky","22":"Louisiana",
    "23":"Maine","24":"Maryland","25":"Massachusetts","26":"Michigan","27":"Minnesota",
    "28":"Mississippi","29":"Missouri","30":"Montana","31":"Nebraska","32":"Nevada",
    "33":"New Hampshire","34":"New Jersey","35":"New Mexico","36":"New York",
    "37":"North Carolina","38":"North Dakota","39":"Ohio","40":"Oklahoma","41":"Oregon",
    "42":"Pennsylvania","44":"Rhode Island","45":"South Carolina","46":"South Dakota",
    "47":"Tennessee","48":"Texas","49":"Utah","50":"Vermont","51":"Virginia",
    "53":"Washington","54":"West Virginia","55":"Wisconsin","56":"Wyoming",
}

# Continental US FIPS only (excludes territories + AK/HI for default view)
CONTINENTAL_FIPS = {k for k, v in STATE_FIPS.items()
                    if k not in ("02","15","60","66","69","72","78")}

# ── Donation data path ────────────────────────────────────────────────────────
# Point this to your actual .xlsx or .csv file, e.g.:
#   r"C:\Users\ariya\Downloads\donations.xlsx"
#   r"C:\Users\ariya\Downloads\donations.csv"
DONATION_FILE_PATH = r"C:\Users\ariya\ParkinsonHM\ParkinsonsPT2\donations_zip.xlsx"
 
# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading donation data…")
def load_donations():
    path = DONATION_FILE_PATH
 
    if not os.path.exists(path):
        st.error(f"Donation file not found:\n`{path}`\n\nPlease update DONATION_FILE_PATH in the script.")
        st.stop()
 
    ext = os.path.splitext(path)[1].lower()
 
    # Read file
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    else:
        st.error(f"Unsupported file type: `{ext}`. Use .csv or .xlsx")
        st.stop()
 
    # Normalise column names: strip whitespace, lowercase, underscores
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
 
    # Map common column name variations → standard internal names
    rename_map = {}
    for col in df.columns:
        if col in ("zip_code", "zipcode", "zip"):
            rename_map[col] = "zip"
        elif col in ("state",):
            rename_map[col] = "state"
        elif col in ("gift_amount", "amount", "donation_amount", "gift"):
            rename_map[col] = "gift_amount"
        elif col in ("gift_date", "date", "donation_date"):
            rename_map[col] = "gift_date"
        elif col in ("constituent_id", "id", "donor_id", "constituent"):
            rename_map[col] = "constituent_id"
    df = df.rename(columns=rename_map)
 
    # Validate required columns exist
    required = {"zip", "state", "gift_amount", "gift_date"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing expected columns: {missing}\n\nFound columns: {list(df.columns)}")
        st.stop()
 
    # Clean gift_amount: strip $, commas → float
    if df["gift_amount"].dtype == object:
        df["gift_amount"] = (
            df["gift_amount"]
            .astype(str)
            .str.replace(r"[\$,\s]", "", regex=True)
            .astype(float)
        )
 
    # Clean ZIP: zero-pad to 5 digits
    df["zip"] = df["zip"].astype(str).str.strip().str.zfill(5)
 
    # Parse dates
    df["gift_date"] = pd.to_datetime(df["gift_date"], infer_datetime_format=True, errors="coerce")
 
    # Add year / month helpers
    df["year"]  = df["gift_date"].dt.year
    df["month"] = df["gift_date"].dt.month
 
    # Drop non-US records
    us_states = set(STATE_FIPS.values())
    df = df[df["state"].isin(us_states)].copy()
 
    # Ensure constituent_id exists
    if "constituent_id" not in df.columns:
        df["constituent_id"] = df.index.astype(str)
 
    return df.reset_index(drop=True)
 
@st.cache_resource(show_spinner="Loading ZIP shapefile – this may take a moment…")
def load_zip_gdf():
    if not os.path.exists(ZIP_SHP_PATH):
        st.error(f"ZIP shapefile not found at:\n`{ZIP_SHP_PATH}`\n\nPlease update ZIP_SHP_PATH in the script.")
        st.stop()
    gdf = gpd.read_file(ZIP_SHP_PATH)
    gdf = gdf.to_crs(epsg=4326)
    gdf = gdf.rename(columns={"ZCTA5CE20": "zip"})
    # Simplify geometry for faster rendering
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.01, preserve_topology=True)
    # Keep only continental US ZIPs (first 2 digits = state FIPS prefix)
    # ZIP codes starting with known continental state prefixes
    gdf["statefp2"] = gdf["zip"].str[:2]
    # We can't perfectly filter ZIPs by state FIPS this way, so we keep all
    # and let the choropleth only color those with data
    return gdf
 
@st.cache_resource(show_spinner="Loading county shapefile…")
def load_county_gdf():
    if not os.path.exists(COUNTY_SHP_PATH):
        return None
    gdf = gpd.read_file(COUNTY_SHP_PATH)
    gdf = gdf.to_crs(epsg=4326)
    gdf["STATEFP"] = gdf["STATEFP"].astype(str).str.zfill(2)
    gdf["state_name"] = gdf["STATEFP"].map(STATE_FIPS)
    gdf = gdf.rename(columns={"NAME": "county_name"})
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.01, preserve_topology=True)
    return gdf
 
@st.cache_resource(show_spinner="Loading state boundaries…")
def load_state_gdf():
    # Use naturalearth bundled with geopandas as fallback, or derive from counties
    try:
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
        us = world[world["iso_a3"] == "USA"].copy()
        return us
    except Exception:
        return None
# ── Aggregation helpers ───────────────────────────────────────────────────────
def aggregate_by_zip(df):
    agg = df.groupby("zip").agg(
        total_donations=("gift_amount", "sum"),
        num_donors=("constituent_id", "nunique"),
        avg_gift=("gift_amount", "mean"),
    ).reset_index()
    return agg

def aggregate_by_state(df):
    agg = df.groupby("state").agg(
        total_donations=("gift_amount", "sum"),
        num_donors=("constituent_id", "nunique"),
        avg_gift=("gift_amount", "mean"),
    ).reset_index()
    return agg

def compute_summary(df):
    return {
        "total": df["gift_amount"].sum(),
        "donors": df["constituent_id"].nunique(),
        "avg_gift": df["gift_amount"].mean() if len(df) else 0,
        "records": len(df),
    }

# ── Map builders ──────────────────────────────────────────────────────────────
def make_choropleth_color(val, vmin, vmax, palette=None):
    """
    Return a hex color from a yellow → red gradient using log scale
    so mid-range values get visible colors, not just extremes.
    """
    if pd.isna(val) or vmax == vmin:
        return "#f5f5f5"

    # Use log scale to prevent outliers from washing out the gradient
    log_val  = np.log1p(max(val,  0))
    log_vmin = np.log1p(max(vmin, 0))
    log_vmax = np.log1p(max(vmax, 0))

    if log_vmax == log_vmin:
        return "#f5f5f5"

    ratio = (log_val - log_vmin) / (log_vmax - log_vmin)
    ratio = max(0.0, min(1.0, float(ratio)))

    # 5-stop gradient: light yellow → yellow → orange → red-orange → deep red
    stops = [
        (0.00, (255, 249, 196)),   # soft yellow
        (0.25, (254, 217, 118)),   # yellow
        (0.50, (253, 141,  60)),   # orange
        (0.75, (240,  59,  32)),   # red-orange
        (1.00, (177,   0,  38)),   # deep red
    ]

    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= ratio <= t1:
            local = (ratio - t0) / (t1 - t0)
            r = int(c0[0] + local * (c1[0] - c0[0]))
            g = int(c0[1] + local * (c1[1] - c0[1]))
            b = int(c0[2] + local * (c1[2] - c0[2]))
            return f"#{r:02x}{g:02x}{b:02x}"

    return f"#{stops[-1][1][0]:02x}{stops[-1][1][1]:02x}{stops[-1][1][2]:02x}"

def build_zip_map(zip_gdf, donation_agg, center=(39.5, -98.35), zoom=4):
    """Build folium map with ZIP-level choropleth."""
    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles="cartodbpositron",
        prefer_canvas=True,
    )

    # Merge geodata with aggregated donations
    merged = zip_gdf.merge(donation_agg, on="zip", how="left")

    vmin = donation_agg["total_donations"].min()
    vmax = donation_agg["total_donations"].max()

    def style_fn(feature):
        val = feature["properties"].get("total_donations", None)
        has_data = val is not None and not pd.isna(val)
        fill = make_choropleth_color(val, vmin, vmax) if has_data else "transparent"
        return {
            "fillColor": fill,
            "fillOpacity": 0.75 if has_data else 0.0,
            # Hide borders by default; they appear on hover via highlight_fn.
            "color": "transparent",
            "weight": 0,
        }

    def highlight_fn(feature):
        # On hover: show a black outline and slightly stronger fill opacity.
        return {"weight": 2, "color": "#000000", "fillOpacity": 0.85}

    folium.GeoJson(
        merged.__geo_interface__,
        name="ZIP Codes",
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=["zip", "total_donations", "num_donors", "avg_gift"],
            aliases=["ZIP Code", "Total Donations ($)", "# Donors", "Avg Gift ($)"],
            localize=True,
            sticky=True,
        ),
    ).add_to(m)

    # Color legend (manual)
    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
         padding:12px 16px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,0.15);
         font-family:sans-serif;font-size:12px;">
      <b style="display:block;margin-bottom:6px;">Total Donations</b>
      <div style="display:flex;align-items:center;gap:6px;">
        <div style="width:120px;height:12px;
                    background:linear-gradient(to right,#fff9c4,#fed976,#fd8d3c,#f03b20,#b10026);
                    border-radius:2px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;width:120px;margin-top:2px;">
        <span>Low</span><span>High (log scale)</span>
      </div>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl().add_to(m)
    return m

def build_state_outline_map(center=(39.5, -98.35), zoom=4):
    """Minimal base map with just tile + placeholder message."""
    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles="cartodbpositron",
    )
    return m

# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🗺️ Donor Intelligence")
        st.markdown("---")

        # Map level selector
        st.markdown('<div class="section-header">Map Level</div>', unsafe_allow_html=True)
        map_level = st.radio(
            "Geographic level",
            ["State", "County", "ZIP"],
            index=2,
            label_visibility="collapsed",
        )

        st.markdown("---")

        # ── LOCATION FILTERS (placeholder) ───────────────────────────────
        st.markdown('<div class="section-header">📍 Location Filters</div>', unsafe_allow_html=True)
        st.caption("Placeholder – not yet wired")

        st.multiselect("State", options=["(all states)"], default=[], disabled=True, key="ph_state")
        st.multiselect("Chapter / Region", options=[], default=[], disabled=True, key="ph_chapter")
        st.text_input("ZIP Code Search", placeholder="e.g. 90274", disabled=True, key="ph_zip")
        st.multiselect("County", options=[], default=[], disabled=True, key="ph_county")
        st.toggle("Show Strategic Regions", value=False, disabled=True, key="ph_strategic")

        st.markdown("---")

        # ── DONATION FILTERS (placeholder) ───────────────────────────────
        st.markdown('<div class="section-header">Donation Filters</div>', unsafe_allow_html=True)
        st.caption("🔜 Placeholder – not yet wired")

        st.selectbox("Min Gift Amount", ["Any", "≥ $100", "≥ $500", "≥ $1,000", "≥ $5,000"],
                     disabled=True, key="ph_mingift")
        st.slider("Custom Gift Range ($)", 0, 50000, (0, 50000), disabled=True, key="ph_range")

        st.markdown("---")

        # ── TIME FILTERS (placeholder) ────────────────────────────────────
        st.markdown('<div class="section-header">Time Filters</div>', unsafe_allow_html=True)
        st.caption("Placeholder – not yet wired")

        st.multiselect("Year", options=[], default=[], disabled=True, key="ph_year")
        st.multiselect("Month", options=[], default=[], disabled=True, key="ph_month")

        st.markdown("---")

        # ── EVENT FILTERS (placeholder) ───────────────────────────────────
        st.markdown('<div class="section-header">Event-Based Filter</div>', unsafe_allow_html=True)
        st.caption("Placeholder – not yet wired")

        st.date_input("Event Date", disabled=True, key="ph_eventdate")
        st.text_input("Event Location", placeholder="City, State", disabled=True, key="ph_eventloc")

        st.markdown("---")
        st.caption("Filters will auto-populate once data is connected.")

    return map_level

# ── Metric cards ──────────────────────────────────────────────────────────────
def render_metrics(summary):
    cols = st.columns(4)
    cards = [
        ("Total Donations", f"${summary['total']:,.2f}"),
        ("# Donors", f"{summary['donors']:,}"),
        ("Avg Gift", f"${summary['avg_gift']:,.2f}"),
        ("Records", f"{summary['records']:,}"),
    ]
    for col, (label, value) in zip(cols, cards):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
        </div>""", unsafe_allow_html=True)

# ── Main app ──────────────────────────────────────────────────────────────────
def main():
    map_level = render_sidebar()

    st.title("Donor & Wealth Geographic Intelligence")
    st.markdown(f"**Map Level:** {map_level} &nbsp;|&nbsp; Showing sample donation data")

    # Load data
    donations = load_donations()
    summary = compute_summary(donations)

    # Metrics row
    render_metrics(summary)
    st.markdown("---")

    # ── Map rendering ─────────────────────────────────────────────────────
    col_map, col_info = st.columns([4, 1])

    with col_map:
        if map_level == "ZIP":
            with st.spinner("Rendering ZIP-level map…"):
                zip_gdf = load_zip_gdf()
                donation_agg = aggregate_by_zip(donations)
                folium_map = build_zip_map(zip_gdf, donation_agg)

            st_folium(
                folium_map,
                use_container_width=True,
                height=620,
                returned_objects=[],
            )

        elif map_level == "County":
            st.info("County-level choropleth coming soon. Load the county shapefile and aggregate by county FIPS.", icon="🏗️")
            county_gdf = load_county_gdf()
            if county_gdf is not None:
                m = folium.Map(location=[39.5, -98.35], zoom_start=4, tiles="cartodbpositron")
                folium.GeoJson(
                    county_gdf[county_gdf["STATEFP"].isin(CONTINENTAL_FIPS)].__geo_interface__,
                    name="Counties",
                    style_function=lambda x: {"color": "#94a3b8", "weight": 0.5, "fillOpacity": 0},
                    tooltip=folium.GeoJsonTooltip(fields=["county_name", "state_name"],
                                                   aliases=["County", "State"]),
                ).add_to(m)
                st_folium(m, use_container_width=True, height=620, returned_objects=[])

        else:  # State level
            st.info("State-level choropleth will use aggregated donation totals per state.", icon="🏗️")
            m = folium.Map(location=[39.5, -98.35], zoom_start=4, tiles="cartodbpositron")
            st_folium(m, use_container_width=True, height=620, returned_objects=[])

    with col_info:
        st.markdown("#### Top ZIPs")
        agg = aggregate_by_zip(donations).sort_values("total_donations", ascending=False)
        for _, row in agg.head(8).iterrows():
            st.markdown(f"""
            <div style="padding:8px;margin-bottom:6px;background:#f1f5f9;border-radius:6px;font-size:13px;">
              <b>{row['zip']}</b><br/>
              <span style="color:#2563eb;">${row['total_donations']:,.0f}</span>
              &nbsp;·&nbsp; {int(row['num_donors'])} donor(s)
            </div>""", unsafe_allow_html=True)

        st.markdown("#### Strategic Score")
        st.markdown("""
        <div style="background:#fef9c3;padding:10px;border-radius:6px;font-size:12px;color:#713f12;">
        Strategic region detection (high wealth + low donations) will appear here once wealth data is connected.
        </div>""", unsafe_allow_html=True)

    # ── Data preview ──────────────────────────────────────────────────────
    with st.expander("Raw Donation Data Preview", expanded=False):
        st.dataframe(donations, use_container_width=True)


if __name__ == "__main__":
    main()

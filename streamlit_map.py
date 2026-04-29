#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Donor & Wealth Geographic Intelligence Application
Map Page – Streamlit Implementation (Folium Version)
"""

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import os
import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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
    [data-testid="stSidebar"] { background: #1e293b; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stMultiSelect label { color: #94a3b8 !important; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

#import a few functions from neon_functions
from neon_functions import get_table, getengine

# --- 1. LOAD CORE DATA ---
#editing this --> to draw from neon instead of csv
if "donation_version" not in st.session_state:
    st.session_state.donation_version = 0
@st.cache_data(show_spinner="Loading donation data…")
def load_donations(version):
    
    #commenting out old version
    '''
    path = os.path.join(BASE_DIR, 'valid_donation_us_50states_only.csv')
    if not os.path.exists(path):
        st.error(f"Donation file not found: `{path}`")
        st.stop()   
    df = pd.read_csv(path)
    '''
    #new section that connects to neon
    engine = getengine()
    df = get_table(engine, "donation_table")
    
    #cleaning for map population
    df['Gift Amount'] = pd.to_numeric(df['Gift Amount'], errors='coerce')
    df['Gift Date'] = pd.to_datetime(df['Gift Date'], errors='coerce')
    df['Zip Code'] = df['Zip Code'].astype(str).str.zfill(5).str[:5]
    df['Regions'] = df['Regions'].fillna("Unknown Region")
    df['Chapters'] = df['Chapters'].fillna("Unknown Chapter")
    df = df.rename(columns = {'county':'County'})
    return df

donations_df = load_donations(st.session_state.donation_version)
st.session_state.donation_version = 0


# --- 2. FOLIUM CHOROPLETH UTILS ---
def make_choropleth_color(val, vmin, vmax):
    if pd.isna(val) or vmax == vmin: return "#f5f5f5"
    log_val  = np.log1p(max(val,  0))
    log_vmin = np.log1p(max(vmin, 0))
    log_vmax = np.log1p(max(vmax, 0))
    if log_vmax == log_vmin: return "#f5f5f5"
    ratio = max(0.0, min(1.0, float((log_val - log_vmin) / (log_vmax - log_vmin))))
    stops = [
        (0.00, (255, 249, 196)), (0.25, (254, 217, 118)),
        (0.50, (253, 141,  60)), (0.75, (240,  59,  32)),
        (1.00, (177,   0,  38))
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

def add_legend(m):
    legend_html = """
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


# --- 3. DYNAMIC SHAPEFILE LOADING ---
@st.cache_data
def get_map_data(level, df):
    """
    Returns the aggressively aggregated geometry for Folium parsing.
    """
    if level == "State":
        shp_path = os.path.join(BASE_DIR, 'shapefiles', 'tl_2025_us_state', 'tl_2025_us_state.shp')
        gdf = gpd.read_file(shp_path).to_crs(epsg=4326)
        gdf = gdf[~gdf['STUSPS'].isin(['AK', 'HI', 'PR', 'GU', 'VI', 'AS', 'MP'])]
        grouped = df.groupby('State').agg(Total_Amount=('Gift Amount', 'sum'), Donor_Count=('Constituent ID', 'nunique'), Avg_Gift=('Gift Amount', 'mean')).reset_index()
        merged = gdf.merge(grouped, left_on='NAME', right_on='State', how='left')
        hover_col = 'NAME'
        
    elif level == "County":
        shp_path = os.path.join(BASE_DIR, 'shapefiles', 'cb_2018_us_county_500k', 'cb_2018_us_county_500k.shp')
        gdf = gpd.read_file(shp_path).to_crs(epsg=4326)
        gdf = gdf[~gdf['STATEFP'].isin(['02', '15', '72', '66', '78', '60', '69'])] 
        
        fips_to_state = {
            '01': 'Alabama', '04': 'Arizona', '05': 'Arkansas', '06': 'California',
            '08': 'Colorado', '09': 'Connecticut', '10': 'Delaware', '11': 'District of Columbia',
            '12': 'Florida', '13': 'Georgia', '16': 'Idaho', '17': 'Illinois',
            '18': 'Indiana', '19': 'Iowa', '20': 'Kansas', '21': 'Kentucky', '22': 'Louisiana',
            '23': 'Maine', '24': 'Maryland', '25': 'Massachusetts', '26': 'Michigan', '27': 'Minnesota',
            '28': 'Mississippi', '29': 'Missouri', '30': 'Montana', '31': 'Nebraska', '32': 'Nevada',
            '33': 'New Hampshire', '34': 'New Jersey', '35': 'New Mexico', '36': 'New York',
            '37': 'North Carolina', '38': 'North Dakota', '39': 'Ohio', '40': 'Oklahoma', '41': 'Oregon',
            '42': 'Pennsylvania', '44': 'Rhode Island', '45': 'South Carolina', '46': 'South Dakota',
            '47': 'Tennessee', '48': 'Texas', '49': 'Utah', '50': 'Vermont', '51': 'Virginia',
            '53': 'Washington', '54': 'West Virginia', '55': 'Wisconsin', '56': 'Wyoming'
        }
        gdf['State_Name'] = gdf['STATEFP'].map(fips_to_state)
        
        grouped = df.groupby(['State', 'County']).agg(Total_Amount=('Gift Amount', 'sum'), Donor_Count=('Constituent ID', 'nunique'), Avg_Gift=('Gift Amount', 'mean')).reset_index()
        merged = gdf.merge(grouped, left_on=['State_Name', 'NAME'], right_on=['State', 'County'], how='left')
        
        merged['Hover_Label'] = merged['NAME'] + ', ' + merged['State_Name']
        hover_col = 'Hover_Label'
        
    elif level == "ZIP Code":
        pq_path = os.path.join(BASE_DIR, 'geopandas_visualizations', 'zipcode_data', 'tl_2025_us_zcta520.parquet')
        gdf = gpd.read_parquet(pq_path).to_crs(epsg=4326)
        gdf['ZCTA5CE20'] = gdf['ZCTA5CE20'].astype(str).str.zfill(5)
        
        states_to_drop = ['Alaska', 'Hawaii', 'Puerto Rico', 'Guam', 'Virgin Islands', 'American Samoa', 'Northern Mariana Islands']
        continental_df = df[~df['State'].isin(states_to_drop)]
        
        grouped = continental_df.groupby('Zip Code').agg(Total_Amount=('Gift Amount', 'sum'), Donor_Count=('Constituent ID', 'nunique'), Avg_Gift=('Gift Amount', 'mean')).reset_index()
        merged = gdf.merge(grouped, left_on='ZCTA5CE20', right_on='Zip Code', how='inner')
        hover_col = 'Zip Code'
        
    elif level in ["Chapter", "Region"]:
        shp_path = os.path.join(BASE_DIR, 'shapefiles', 'tl_2025_us_state', 'tl_2025_us_state.shp')
        gdf = gpd.read_file(shp_path).to_crs(epsg=4326)
        gdf = gdf[~gdf['STUSPS'].isin(['AK', 'HI', 'PR', 'GU', 'VI', 'AS', 'MP'])]
        
        try:
            mapping_df = pd.read_csv(os.path.join(BASE_DIR, 'state_chapter_region.csv'))
        except FileNotFoundError:
            mapping_df = df[['State', 'Regions', 'Chapters']].drop_duplicates().dropna(subset=['State'])
            
        mapped_gdf = gdf.merge(mapping_df, left_on='NAME', right_on='State', how='inner')
        
        dissolve_col = 'Chapters' if level == "Chapter" else 'Regions'
        gdf_dissolved = mapped_gdf.dissolve(by=dissolve_col).reset_index()
        
        group_col = 'Chapters' if level == "Chapter" else 'Regions'
        grouped = df.groupby(group_col).agg(Total_Amount=('Gift Amount', 'sum'), Donor_Count=('Constituent ID', 'nunique'), Avg_Gift=('Gift Amount', 'mean')).reset_index()
        
        merged = gdf_dissolved.merge(grouped, left_on=dissolve_col, right_on=group_col, how='left')
        hover_col = dissolve_col


    # Simplify complex geometries for UI speed
    if 'geometry' in merged.columns and level in ["State", "Chapter", "Region", "County"]:
        merged['geometry'] = merged['geometry'].simplify(tolerance=0.01, preserve_topology=True)
    elif 'geometry' in merged.columns and level == "ZIP Code":
        merged['geometry'] = merged['geometry'].simplify(tolerance=0.04, preserve_topology=True)

    if level != "ZIP Code":
        merged['Total_Amount'] = merged['Total_Amount'].fillna(0)
        merged['Donor_Count'] = merged['Donor_Count'].fillna(0)
        
    return merged, hover_col

def render_folium_map(merged_gdf, hover_col):
    m = folium.Map(location=[39.5, -98.35], zoom_start=4, tiles="cartodbpositron", prefer_canvas=True)

    if merged_gdf.empty:
        return m

    # Remove totally empty columns or fully NaNs inside Total_Amount to limit visual bugs
    vmin = merged_gdf["Total_Amount"].min() if not merged_gdf["Total_Amount"].isna().all() else 0
    vmax = merged_gdf["Total_Amount"].max() if not merged_gdf["Total_Amount"].isna().all() else 0

    def style_fn(feature):
        val = feature["properties"].get("Total_Amount", None)
        has_data = val is not None and not pd.isna(val)
        return {
            "fillColor": make_choropleth_color(val, vmin, vmax) if has_data else "transparent",
            "fillOpacity": 0.75 if has_data else 0.0,
            "color": "#94a3b8" if hover_col != "Zip Code" else "transparent",
            "weight": 1 if hover_col != "Zip Code" else 0,
        }
        
    folium.GeoJson(
        merged_gdf.__geo_interface__,
        name="Map Data",
        style_function=style_fn,
        highlight_function=lambda x: {"weight": 2, "color": "#000000", "fillOpacity": 0.85},
        tooltip=folium.GeoJsonTooltip(
            fields=[hover_col, "Total_Amount", "Donor_Count", "Avg_Gift"], 
            aliases=["Name", "Donations ($)", "Donors", "Avg Gift ($)"], 
            localize=True, 
            sticky=True
        ),
    ).add_to(m)
    
    add_legend(m)
    return m


# --- 4. METRIC CARDS ---
def render_metrics(df):
    total = df["Gift Amount"].sum()
    donors = df["Constituent ID"].nunique()
    avg_gift = df["Gift Amount"].mean() if len(df) else 0
    records = len(df)
    
    cols = st.columns(4)
    cards = [
        ("Total Donations", f"${total:,.2f}"),
        ("# Donors", f"{donors:,}"),
        ("Avg Gift", f"${avg_gift:,.2f}"),
        ("Records", f"{records:,}"),
    ]
    for col, (label, value) in zip(cols, cards):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
        </div>""", unsafe_allow_html=True)


# --- MAIN ---
def show_map():
    st.title("Donor & Wealth Geographic Intelligence")
    
    st.sidebar.header("1. Choose View Level")
    view_level = st.sidebar.selectbox(
        "Select Map Level:",
        ["County", "State", "ZIP Code", "Chapter", "Region"]
    )

    st.sidebar.header("2. Data Filters")
    donor_category = st.sidebar.radio("Donor Category:", ("Moving Day Donors ($100+)", "All Donors ($1000+)"))

    min_date = donations_df['Gift Date'].min()
    max_date = donations_df['Gift Date'].max()
    
    # Handle NaN dates safely for widget
    if pd.isna(min_date): min_date = datetime.date(2000, 1, 1)
    else: min_date = min_date.date()
    if pd.isna(max_date): max_date = datetime.date.today()
    else: max_date = max_date.date()

    date_range = st.sidebar.date_input("Gift Date Range:", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    if 'Regions' in donations_df.columns:
        selected_regions = st.sidebar.multiselect("Filter by Regions:", options=sorted(donations_df['Regions'].dropna().unique()))
    else: selected_regions = []
    
    if 'Chapters' in donations_df.columns:
        selected_chapters = st.sidebar.multiselect("Filter by Chapters:", options=sorted(donations_df['Chapters'].dropna().unique()))
    else: selected_chapters = []

    # APPLY DATA FILTERS
    filtered_df = donations_df.copy()

    if len(date_range) == 2:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        filtered_df = filtered_df[(filtered_df['Gift Date'] >= start_dt) & 
                                  (filtered_df['Gift Date'] <= end_dt)]

    if donor_category == "Moving Day Donors ($100+)":
        filtered_df = filtered_df[filtered_df['Gift Amount'] >= 100]
    else:
        filtered_df = filtered_df[filtered_df['Gift Amount'] >= 1000]

    if selected_regions:
        filtered_df = filtered_df[filtered_df['Regions'].isin(selected_regions)]
    if selected_chapters:
        filtered_df = filtered_df[filtered_df['Chapters'].isin(selected_chapters)]

    # Dynamic metrics display
    st.markdown(f"**Map Level:** {view_level} &nbsp;|&nbsp; Category: **{donor_category}**")
    render_metrics(filtered_df)
    st.markdown("---")

    col_map, col_info = st.columns([4, 1])

    with col_map:
        with st.spinner(f"Rendering {view_level}-level map… (Folium)"):
            map_data, hover_name_col = get_map_data(view_level, filtered_df)
            folium_map = render_folium_map(map_data, hover_name_col)
            
        st_folium(folium_map, width='stretch', height=620, returned_objects=[])

    with col_info:
        st.markdown(f"#### Top {view_level}s")
        group_col = ""
        if view_level == "ZIP Code": group_col = "Zip Code"
        elif view_level == "Chapter": group_col = "Chapters" 
        elif view_level == "Region": group_col = "Regions"
        elif view_level == "State": group_col = "State"
        elif view_level == "County": group_col = "County"
        
        if group_col and group_col in filtered_df.columns:
            agg = filtered_df.groupby(group_col).agg(total=("Gift Amount", "sum"), num=("Constituent ID", "nunique")).sort_values("total", ascending=False)
            for idx, row in agg.head(8).iterrows():
                st.markdown(f"""
                <div style="padding:8px;margin-bottom:6px;background:#f1f5f9;border-radius:6px;font-size:13px;">
                  <b style="color:#2563eb;">{idx}</b><br/>
                  <span style="color:#2563eb;">${row['total']:,.0f} &nbsp;·&nbsp; {int(row['num'])} donor(s)</span>
                </div>""", unsafe_allow_html=True)
                
        st.markdown("#### Strategic Score")
        st.markdown("""
        <div style="background:#fef9c3;padding:10px;border-radius:6px;font-size:12px;color:#713f12;">
        Strategic region detection (high wealth + low donations) will appear here once wealth data is connected.
        </div>""", unsafe_allow_html=True)

    # VIEW RAW DATA & EXPORTS
    st.markdown("---")
    st.markdown("### 📥 Export Filtered Data")
    if not filtered_df.empty:
        cols_to_export = [c for c in ['Constituent ID', 'Zip Code', 'city', 'State', 'Regions', 'Chapters'] if c in filtered_df.columns]
        export_df = filtered_df[cols_to_export].drop_duplicates()
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Constituent IDs (CSV)", data=csv, file_name=f'filtered_ids_{view_level.replace(" ", "_")}.csv', mime='text/csv')
    else:
        st.warning("No data available to export.")
        
    with st.expander("Raw Donation Data Preview", expanded=False):
        st.dataframe(filtered_df.head(1000), width='stretch')

if __name__ == "__main__":
    st.set_page_config(
        page_title="Donor Geographic Intelligence",
        page_icon="🗺️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    show_map()

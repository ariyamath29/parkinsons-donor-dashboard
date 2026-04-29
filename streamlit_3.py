#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 11:31:24 2026

@author: emersonfrost
"""

# Streamlit app for map display w/ two tabs


import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import streamlit as st

warnings.filterwarnings("ignore")

# ── Resolve data file relative to this script 
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(_HERE, "valid_donation_us.csv")

# ── Page config 
st.set_page_config(
    page_title="PF Donor Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global styles
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  h1, h2, h3 { font-family: 'DM Serif Display', serif; }
  #MainMenu, footer { visibility: hidden; }

  div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(229, 57, 53, 0.25);
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
  }
  div[data-testid="metric-container"] label {
    color: #e53935 !important;
    font-weight: 600;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #f5f5f5 !important;
    font-size: 1.6rem !important;
    font-family: 'DM Serif Display', serif !important;
  }

  .section-header {
    color: #e53935;
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    margin: 2rem 0 0.5rem 0;
    border-bottom: 2px solid rgba(229,57,53,0.3);
    padding-bottom: 6px;
  }

  .insight-box {
    background: linear-gradient(135deg, #1a1a2e, #0f3460);
    border-left: 4px solid #e53935;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin: 10px 0;
    color: #e0e0e0;
    font-size: 0.88rem;
    line-height: 1.6;
  }
  .insight-box strong { color: #ef9a9a; }
</style>
""", unsafe_allow_html=True)

# ── Matplotlib dark theme ──────────────────────────────────────────────────────
DARK_BG = "#0d0d1a"
CARD_BG = "#1a1a2e"
RED     = "#e53935"
ACCENT  = "#4fc3f7"
TEXT    = "#e0e0e0"
GRID    = "#2a2a4a"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   CARD_BG,
    "axes.edgecolor":   GRID,
    "axes.labelcolor":  TEXT,
    "axes.titlecolor":  TEXT,
    "xtick.color":      TEXT,
    "ytick.color":      TEXT,
    "text.color":       TEXT,
    "grid.color":       GRID,
    "grid.alpha":       0.5,
    "legend.facecolor": CARD_BG,
    "legend.edgecolor": GRID,
    "font.family":      "sans-serif",
})

# Load data
@st.cache_data(show_spinner="Loading donation data...")
def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Could not find '{os.path.basename(DATA_FILE)}'.\n"
            
        )

    # 
    df = pd.read_csv(DATA_FILE, dtype={"Zip Code": str})

    df.columns = (
        df.columns
        .str.lower()
        .str.strip()
        .str.replace(" ", "_")
    )

    df["gift_date"]  = pd.to_datetime(df["gift_date"])
    df["year"]       = df["gift_date"].dt.year
    df["month"]      = df["gift_date"].dt.month
    df["year_month"] = df["gift_date"].dt.to_period("M")
    df["month_ts"]   = df["gift_date"].dt.to_period("M").dt.to_timestamp()

    # Donation size tiers
    bins   = [0, 100, 500, 1_000, 5_000, 10_000, np.inf]
    labels = ["<$100", "$100-500", "$500-1K", "$1K-5K", "$5K-10K", "$10K+"]
    df["donation_tier"] = pd.cut(df["gift_amount"], bins=bins, labels=labels)

    # Repeat donor flag — from PFAnalysis.py donor_summary
    donor_counts = df.groupby("constituent_id")["gift_amount"].count()
    df["repeat_donor"] = df["constituent_id"].map(donor_counts > 1)

    return df

# State Coordinate Directory
STATE_COORDS = {
    "Alabama":(32.806671,-86.791130),"Alaska":(61.370716,-152.404419),
    "Arizona":(33.729759,-111.431221),"Arkansas":(34.969704,-92.373123),
    "California":(36.116203,-119.681564),"Colorado":(39.059811,-105.311104),
    "Connecticut":(41.597782,-72.755371),"Delaware":(39.318523,-75.507141),
    "Florida":(27.766279,-81.686783),"Georgia":(33.040619,-83.643074),
    "Hawaii":(21.094318,-157.498337),"Idaho":(44.240459,-114.478828),
    "Illinois":(40.349457,-88.986137),"Indiana":(39.849426,-86.258278),
    "Iowa":(42.011539,-93.210526),"Kansas":(38.526600,-96.726486),
    "Kentucky":(37.668140,-84.670067),"Louisiana":(31.169960,-91.867805),
    "Maine":(44.693947,-69.381927),"Maryland":(39.063946,-76.802101),
    "Massachusetts":(42.230171,-71.530106),"Michigan":(43.326618,-84.536095),
    "Minnesota":(45.694454,-93.900192),"Mississippi":(32.741646,-89.678696),
    "Missouri":(38.456085,-92.288368),"Montana":(46.921925,-110.454353),
    "Nebraska":(41.125370,-98.268082),"Nevada":(38.313515,-117.055374),
    "New Hampshire":(43.452492,-71.563896),"New Jersey":(40.298904,-74.521011),
    "New Mexico":(34.840515,-106.248482),"New York":(42.165726,-74.948051),
    "North Carolina":(35.630066,-79.806419),"North Dakota":(47.528912,-99.784012),
    "Ohio":(40.388783,-82.764915),"Oklahoma":(35.565342,-96.928917),
    "Oregon":(44.572021,-122.070938),"Pennsylvania":(40.590752,-77.209755),
    "Rhode Island":(41.680893,-71.511780),"South Carolina":(33.856892,-80.945007),
    "South Dakota":(44.299782,-99.438828),"Tennessee":(35.747845,-86.692345),
    "Texas":(31.054487,-97.563461),"Utah":(40.150032,-111.862434),
    "Vermont":(44.045876,-72.710686),"Virginia":(37.769337,-78.169968),
    "Washington":(47.400902,-121.490494),"West Virginia":(38.491226,-80.954453),
    "Wisconsin":(44.268543,-89.616508),"Wyoming":(42.755966,-107.302490),
    "District of Columbia":(38.897438,-77.026817),
}

# ══════════════════════════════════════════════════════════════════════════════
# APP
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='padding: 2rem 0 1rem 0;'>
  <h1 style='font-family:"DM Serif Display",serif; color:#f5f5f5; font-size:2.4rem; margin:0;'>
    Parkinson's Foundation
  </h1>
  <p style='color:#9e9e9e; font-size:1rem; margin:4px 0 0 0; letter-spacing:0.05em;'>
    DONOR INTELLIGENCE DASHBOARD
  </p>
</div>
""", unsafe_allow_html=True)

df_raw = load_data()

tab_a, tab_b = st.tabs(["Interactive Map", "Data Analysis"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB A — Interactive Map
# ══════════════════════════════════════════════════════════════════════════════
with tab_a:
    st.header("Interactive Map")

# ══════════════════════════════════════════════════════════════════════════════
# TAB B — Data Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_b:
    st.header("Data Analysis")
    
    df_raw = load_data()
    # ══════════════════════════════════════════════════════════════════════════
    # ── SMART SEARCH PANEL ────────────────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("""
    <div style='background:linear-gradient(135deg,#1a1a2e,#0f3460);
                border:1px solid rgba(229,57,53,0.35); border-radius:14px;
                padding:20px 24px 16px 24px; margin-bottom:18px;'>
      <p style='color:#e53935; font-family:"DM Serif Display",serif;
                font-size:1.2rem; margin:0 0 4px 0;'>Search & Filter</p>
      <p style='color:#9e9e9e; font-size:0.8rem; margin:0;'>
        Filter by any combination of geography, time, and gift size.
        All charts below update instantly.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Row 1: Geographic search ──────────────────────────────────────────────
    geo1, geo2, geo3, geo4 = st.columns([2, 2, 2, 2])

    with geo1:
        all_states = sorted(df_raw["state"].dropna().unique().tolist())
        sel_states = st.multiselect(
            "State",
            options=all_states,
            default=[],
            placeholder="All states",
            key="sel_states"
        )

    with geo2:
        # County options — cascades after state filter if states selected
        county_pool = df_raw if not sel_states else df_raw[df_raw["state"].isin(sel_states)]
        all_counties = sorted(county_pool["county"].dropna().unique().tolist()) if "county" in county_pool.columns else []
        sel_counties = st.multiselect(
            "County",
            options=all_counties,
            default=[],
            placeholder="All counties",
            key="sel_counties"
        )

    with geo3:
        # City options — cascades after state + county
        city_pool = county_pool
        if sel_counties:
            city_pool = city_pool[city_pool["county"].isin(sel_counties)]
        all_cities = sorted(city_pool["city"].dropna().unique().tolist()) if "city" in city_pool.columns else []
        sel_cities = st.multiselect(
            "City",
            options=all_cities,
            default=[],
            placeholder="All cities",
            key="sel_cities"
        )

    with geo4:
        # ZIP options — cascades after all above
        zip_pool = city_pool
        if sel_cities:
            zip_pool = zip_pool[zip_pool["city"].isin(sel_cities)]
        all_zips = sorted(zip_pool["zip_code"].dropna().unique().tolist()) if "zip_code" in zip_pool.columns else []
        sel_zips = st.multiselect(
            "ZIP Code",
            options=all_zips,
            default=[],
            placeholder="All ZIPs",
            key="sel_zips"
        )

    # ── Row 2: Time + Amount ──────────────────────────────────────────────────
    tf1, tf2, tf3, tf4 = st.columns([2, 2, 2, 3])
# Year
    with tf1:
        all_years = sorted(df_raw["year"].dropna().unique().astype(int).tolist())
        sel_years = st.multiselect("Year", options=all_years, default=all_years)
# Month
    with tf2:
        month_names = ["January","February","March","April","May","June",
                       "July","August","September","October","November","December"]
        all_months  = sorted(df_raw["month"].dropna().unique().astype(int).tolist())
        sel_months = st.multiselect(
            "Month",
            options=all_months,
            format_func=lambda m: month_names[m-1],
            default=[],
            placeholder="All months",
            key="sel_months"
        )
# Donation Tier
    with tf3:
        all_tiers = df_raw["donation_tier"].dropna().unique().tolist()
        tier_order = ["<$100", "$100-500", "$500-1K", "$1K-5K", "$5K-10K", "$10K+"]
        all_tiers_sorted = [t for t in tier_order if t in all_tiers]
        sel_tiers = st.multiselect(
            "Donation Tier",
            options=all_tiers_sorted,
            default=[],
            placeholder="All tiers",
            key="sel_tiers"
        )
#Donation Amt
    with tf4:
        max_slider = float(df_raw["gift_amount"].quantile(0.995))
        sel_range  = st.slider("Donation Amount ($)",
                               min_value=float(df_raw["gift_amount"].min()),
                               max_value=max_slider,
                               value=(float(df_raw["gift_amount"].min()), max_slider),
                               format="$%.0f")

    # ── Apply all filters ─────────────────────────────────────────────────────
    df = df_raw.copy()
    if sel_years:
        df = df[df["year"].isin(sel_years)]
    if sel_months:
        df = df[df["month"].isin(sel_months)]
    if sel_states:
        df = df[df["state"].isin(sel_states)]
    if sel_counties and "county" in df.columns:
        df = df[df["county"].isin(sel_counties)]
    if sel_cities and "city" in df.columns:
        df = df[df["city"].isin(sel_cities)]
    if sel_zips and "zip_code" in df.columns:
        df = df[df["zip_code"].isin(sel_zips)]
    if sel_tiers:
        df = df[df["donation_tier"].isin(sel_tiers)]
    df = df[(df["gift_amount"] >= sel_range[0]) & (df["gift_amount"] <= sel_range[1])]

    # ── Active filter summary badge ───────────────────────────────────────────
    active_filters = []
    if sel_states:   active_filters.append(f"**States:** {', '.join(sel_states[:3])}{'…' if len(sel_states)>3 else ''}")
    if sel_counties: active_filters.append(f"**Counties:** {', '.join(sel_counties[:3])}{'…' if len(sel_counties)>3 else ''}")
    if sel_cities:   active_filters.append(f"**Cities:** {', '.join(sel_cities[:3])}{'…' if len(sel_cities)>3 else ''}")
    if sel_zips:     active_filters.append(f"**ZIPs:** {', '.join(sel_zips[:5])}{'…' if len(sel_zips)>5 else ''}")
    if sel_months:  active_filters.append(f"**Months:** {', '.join([month_names[m-1] for m in sorted(sel_months)][:3])}{'…' if len(sel_months)>3 else ''}")
    if sel_tiers:    active_filters.append(f"**Tiers:** {', '.join(sel_tiers)}")

    if active_filters:
        st.markdown(
            "<div style='background:rgba(229,57,53,0.12); border:1px solid rgba(229,57,53,0.3);"
            "border-radius:8px; padding:8px 14px; font-size:0.82rem; color:#e0e0e0; margin-bottom:8px;'>"
            "Active filters: " + "  ·  ".join(active_filters) +
            f"  ·  <strong>{len(df):,} records</strong></div>",
            unsafe_allow_html=True
        )
    else:
        st.caption(f"Showing all {len(df):,} records")

    if df.empty:
        st.warning("No data matches the current filters — try broadening your selection.")
        st.stop()

    st.divider()

    # ── KPI cards (Update whenever the filters change)
    st.markdown('<p class="section-header">Summary Statistics</p>', unsafe_allow_html=True)

    total_raised  = df["gift_amount"].sum()
    avg_gift      = df["gift_amount"].mean()
    median_gift   = df["gift_amount"].median()
    num_gifts     = len(df)
    unique_donors = df["constituent_id"].nunique()
    repeat_rate   = df.groupby("constituent_id")["gift_amount"].count().gt(1).mean()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Raised",       f"${total_raised:,.0f}")
    k2.metric("# of Gifts",         f"{num_gifts:,}")
    k3.metric("Unique Donors",      f"{unique_donors:,}")
    k4.metric("Average Gift",       f"${avg_gift:,.0f}")
    k5.metric("Median Gift",        f"${median_gift:,.0f}")
    k6.metric("Repeat Donor Rate",  f"{repeat_rate:.1%}")

    st.divider()

    # ── Time trend (Chart)
    st.markdown('<p class="section-header">Donations Over Time</p>', unsafe_allow_html=True)

    # Monthly aggregation — 
    monthly = (
        df.groupby("month_ts")["gift_amount"]
        .agg(total_amount="sum", num_donations="count")
        .reset_index()
    )

    tc1, tc2 = st.columns([3, 2])

    with tc1:
        view = st.radio("View by",
                        ["Monthly Total", "# of Gifts", "Average Gift"],
                        horizontal=True)

        fig, ax = plt.subplots(figsize=(8, 3.8))
        if view == "Monthly Total":
            y = monthly["total_amount"]
            ax.fill_between(monthly["month_ts"], y, alpha=0.2, color=RED)
            ax.plot(monthly["month_ts"], y, color=RED, linewidth=2)
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
            ax.set_ylabel("Total Raised")
        elif view == "# of Gifts":
            y = monthly["num_donations"]
            ax.fill_between(monthly["month_ts"], y, alpha=0.2, color=ACCENT)
            ax.plot(monthly["month_ts"], y, color=ACCENT, linewidth=2)
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            ax.set_ylabel("# of Gifts")
        else:
            monthly["avg"] = monthly["total_amount"] / monthly["num_donations"]
            y = monthly["avg"]
            ax.fill_between(monthly["month_ts"], y, alpha=0.2, color="#ffd54f")
            ax.plot(monthly["month_ts"], y, color="#ffd54f", linewidth=2)
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
            ax.set_ylabel("Avg Gift")

        ax.set_xlabel("")
        ax.grid(axis="y", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tc2:
        # Donation tier horizontal bar chart — every label clearly readable
        tier_counts = df["donation_tier"].value_counts().sort_index()
        tier_pcts   = tier_counts / tier_counts.sum() * 100
        colors_d    = ["#37474f", "#546e7a", "#e53935", "#ef5350", "#ef9a9a", "#4fc3f7"]

        fig2, ax2 = plt.subplots(figsize=(4.5, 3.8))
        bars = ax2.barh(
            tier_pcts.index,
            tier_pcts.values,
            color=colors_d[:len(tier_pcts)],
            edgecolor=DARK_BG,
            linewidth=0.5,
            height=0.6,
        )
        for bar, pct in zip(bars, tier_pcts.values):
            ax2.text(
                pct + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%",
                va="center", ha="left",
                fontsize=9, color=TEXT
            )
        ax2.set_xlabel("% of Gifts")
        ax2.set_title("Donation Tiers", fontsize=11, pad=10)
        ax2.set_xlim(0, tier_pcts.max() * 1.2)
        ax2.spines[["top", "right", "left"]].set_visible(False)
        ax2.grid(axis="x", linewidth=0.4)
        ax2.tick_params(axis="y", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    peak_month = monthly.loc[monthly["total_amount"].idxmax(), "month_ts"].strftime("%B %Y")
    st.markdown(f"""
    <div class="insight-box">
      Insight: Peak fundraising month was <strong>{peak_month}</strong>.
     
    </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Histogram — mirrors PFAnalysis.py plt.hist(df['gift_amount'], bins=50) ─
    st.markdown('<p class="section-header">Donation Distribution</p>', unsafe_allow_html=True)

    hc1, hc2 = st.columns([3, 1])
    with hc2:
        log_scale = st.toggle("Log scale", value=True)

    with hc1:
        clip_data = df["gift_amount"].clip(upper=df["gift_amount"].quantile(0.99))
        fig3, ax3 = plt.subplots(figsize=(8, 4))

        if log_scale:
            log_data = np.log10(clip_data[clip_data > 0])
            ax3.hist(log_data, bins=50, color=RED,
                     edgecolor=DARK_BG, linewidth=0.4, alpha=0.85)
            tick_vals   = [2, 3, 4, 5, 6, 7]
            valid_ticks = [t for t in tick_vals
                           if log_data.min() <= t <= log_data.max()]
            ax3.set_xticks(valid_ticks)
            ax3.set_xticklabels([f"$10^{t}" for t in valid_ticks])
            ax3.set_xlabel("Gift Amount (log10 scale)")
        else:
            ax3.hist(clip_data, bins=50, color=RED,
                     edgecolor=DARK_BG, linewidth=0.4, alpha=0.85)
            ax3.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
            ax3.set_xlabel("Gift Amount ($)")

        ax3.set_ylabel("Number of Gifts")
        ax3.set_title("Donation Distribution")
        ax3.grid(axis="y", linewidth=0.5)
        ax3.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()

    st.divider()

    # ── Geographic breakdown ──────────────────────────────────────────────────
    st.markdown('<p class="section-header">Geographic Breakdown</p>', unsafe_allow_html=True)

    # Same aggregations as PFAnalysis.py
    state_summary = df.groupby("state").agg(
        total_donations=("gift_amount", "sum"),
        avg_donation=("gift_amount", "mean"),
        num_donations=("gift_amount", "count"),
        unique_donors=("constituent_id", "nunique")
    ).sort_values("total_donations", ascending=False)

    zip_summary = df.groupby("zip_code").agg(
        total_donations=("gift_amount", "sum"),
        avg_donation=("gift_amount", "mean"),
        num_donations=("gift_amount", "count"),
        unique_donors=("constituent_id", "nunique")
    ).sort_values("total_donations", ascending=False)

    city_summary = df.groupby(["state", "city"]).agg(
        total_amount=("gift_amount", "sum"),
        num_donations=("gift_amount", "count")
    ).sort_values("total_amount", ascending=False)

    gc1, gc2 = st.columns([1, 1])

    with gc1:
        geo_metric = st.radio("Rank states by",
                              ["Total Raised", "# of Gifts", "Avg Gift", "Unique Donors"],
                              horizontal=True)
        top_n = st.slider("Top N states", 5, 25, 10)

        col_map = {
            "Total Raised":  "total_donations",
            "# of Gifts":    "num_donations",
            "Avg Gift":      "avg_donation",
            "Unique Donors": "unique_donors",
        }
        sort_col   = col_map[geo_metric]
        top_states = state_summary.nlargest(top_n, sort_col)[sort_col].sort_values()

        fig4, ax4 = plt.subplots(figsize=(6, max(4, top_n * 0.38)))
        bar_color  = RED if "donation" in sort_col else ACCENT
        bars = ax4.barh(top_states.index, top_states.values,
                        color=bar_color, edgecolor=DARK_BG, linewidth=0.5)

        for bar, val in zip(bars, top_states.values):
            if sort_col == "total_donations":
                label = f"${val/1e6:.1f}M"
            elif sort_col == "avg_donation":
                label = f"${val:,.0f}"
            else:
                label = f"{int(val):,}"
            ax4.text(val * 1.01, bar.get_y() + bar.get_height() / 2,
                     label, va="center", fontsize=8, color=TEXT)

        ax4.set_xlabel(geo_metric)
        ax4.spines[["top", "right", "left"]].set_visible(False)
        ax4.grid(axis="x", linewidth=0.5)
        if sort_col == "total_donations":
            ax4.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"${x/1e6:.0f}M"))
        plt.tight_layout()
        st.pyplot(fig4, use_container_width=True)
        plt.close()

    with gc2:
        st.markdown("**Top 5 ZIP Codes**")
        top_zips = zip_summary.head(5).copy()
        top_zips["total_donations"] = top_zips["total_donations"].apply(
            lambda x: f"${x:,.0f}")
        top_zips["avg_donation"] = top_zips["avg_donation"].apply(
            lambda x: f"${x:,.0f}")
        st.dataframe(top_zips, use_container_width=True)

        st.markdown("<br>**Top 10 Cities**", unsafe_allow_html=True)
        top_cities = city_summary.head(10).copy()
        top_cities["total_amount"] = top_cities["total_amount"].apply(
            lambda x: f"${x:,.0f}")
        st.dataframe(top_cities, use_container_width=True)

    # Donor map
#    st.markdown('<p class="section-header">Donor Geography Map</p>', unsafe_allow_html=True)
  #  map_df = state_summary.reset_index()
 #   map_df["lat"] = map_df["state"].map(
 #       lambda s: STATE_COORDS.get(s, (None, None))[0])
#   map_df["lon"] = map_df["state"].map(
#        lambda s: STATE_COORDS.get(s, (None, None))[1])
#    map_df = map_df.dropna(subset=["lat", "lon"])
#    st.caption("Each point represents a U.S. state.")
#    st.map(map_df[["lat", "lon"]], zoom=3, use_container_width=True)

#    st.divider()
#/ Pareto Curve (maybe keep maybe dont)
    # ── Donor concentration (Pareto) — from PFAnalysis.py ────────────────────
 #    st.markdown('<p class="section-header">Donor Concentration</p>', unsafe_allow_html=True)
 #
 #    donor_summary = df.groupby("constituent_id").agg(
 #        num_donations=("gift_amount", "count"),
 #        total_given=("gift_amount", "sum"),
 #        avg_gift=("gift_amount", "mean")
 #    ).sort_values("total_given", ascending=False)
 #
 #    donor_summary["cumulative_revenue"] = donor_summary["total_given"].cumsum()
 #    donor_summary["cum_percent"] = (
 #        donor_summary["cumulative_revenue"] / donor_summary["total_given"].sum()
 #    )
 #    donor_summary["donor_rank_pct"] = (
 #        np.arange(1, len(donor_summary) + 1) / len(donor_summary)
 #    )
 #
 #    dc1, dc2 = st.columns([2, 1])
 #
 #    with dc1:
 #        fig5, ax5 = plt.subplots(figsize=(7, 3.8))
 #        ax5.plot(donor_summary["donor_rank_pct"] * 100,
 #                 donor_summary["cum_percent"] * 100,
 #                 color=RED, linewidth=2)
 #        ax5.axhline(80, color=ACCENT, linewidth=1,
 #                    linestyle="--", alpha=0.7, label="80% of revenue")
 #        ax5.axvline(20, color="#ffd54f", linewidth=1,
 #                    linestyle="--", alpha=0.7, label="Top 20% of donors")
 #        ax5.set_xlabel("Cumulative % of Donors")
 #        ax5.set_ylabel("Cumulative % of Revenue")
 #        ax5.set_title("Donor Concentration (Pareto Curve)")
 #        ax5.legend(fontsize=8)
 #        ax5.grid(linewidth=0.4)
 #        ax5.spines[["top", "right"]].set_visible(False)
 #        plt.tight_layout()
 #        st.pyplot(fig5, use_container_width=True)
 #        plt.close()

 #    with dc2:
 #        top1_rev  = donor_summary[
 #            donor_summary["donor_rank_pct"] <= 0.01]["total_given"].sum()
      #   top10_rev = donor_summary[
    #       donor_summary["donor_rank_pct"] <= 0.10]["total_given"].sum()
     #   total_rev = donor_summary["total_given"].sum()
     #   st.metric("Top 1% of donors",  f"{top1_rev/total_rev:.1%} of revenue")
      #  st.metric("Top 10% of donors", f"{top10_rev/total_rev:.1%} of revenue")
      #  st.metric("Repeat donor rate", f"{repeat_rate:.1%}")
#
   # st.divider()
    #
    # ── Interactive data table ────────────────────────────────────────────────
    st.markdown('<p class="section-header">Explore the Data</p>', unsafe_allow_html=True)

    ts1, ts2, ts3 = st.columns([2, 2, 2])
    with ts1:
        search_zip  = st.text_input("ZIP starts with…", max_chars=5, placeholder="e.g. 100")
    with ts2:
        search_city = st.text_input("City contains…", placeholder="e.g. Chicago")
    with ts3:
        search_county = st.text_input("County contains…", placeholder="e.g. Cook")

    table_df = df.copy()
    if search_zip:
        table_df = table_df[table_df["zip_code"].str.startswith(search_zip, na=False)]
    if search_city:
        table_df = table_df[table_df["city"].str.contains(search_city, case=False, na=False)]
    if search_county and "county" in table_df.columns:
        table_df = table_df[table_df["county"].str.contains(search_county, case=False, na=False)]

    display_cols = ["constituent_id", "zip_code", "state", "city", "county",
                    "gift_amount", "gift_date", "donation_tier"]

    st.dataframe(
        table_df[display_cols]
            .sort_values("gift_amount", ascending=False)
            .head(500)
            .reset_index(drop=True)
            .style.format({"gift_amount": "${:,.0f}"}),
        use_container_width=True,
        height=340,
    )
    st.caption(f"Showing top 500 rows of {len(table_df):,} filtered records.")

    csv_bytes = table_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered data as CSV",
        data=csv_bytes,
        file_name="pf_donations_filtered.csv",
        mime="text/csv",
    )

    st.divider()

   
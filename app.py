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
import streamlit_map
from neon_functions import getengine, get_table
engine = getengine() 

#session states for buttons later on (data reset)
if "step1_clicked" not in st.session_state:
    st.session_state.step1_clicked = False
if "step2_clicked" not in st.session_state:
    st.session_state.step2_clicked = False
if "step3_clicked" not in st.session_state:
    st.session_state.step3_clicked = False
     
   
warnings.filterwarnings("ignore")

#introducing a few variables needed for strategy tab
ALLOC_COLORS = {
    "short_term"    : "#4CAF50",  # green  — engage now
    "long_term"     : "#FF9800",  # orange — build presence
    "overperforming": "#2196F3",  # blue   — strong community
    "low_priority"  : "#607D8B",  # grey   — limited potential
}
ALLOC_LABELS = {
    "short_term"    : "Short-Term (engage now)",
    "long_term"     : "Long-Term (build presence)",
    "overperforming": "Overperforming (nurture)",
    "low_priority"  : "Low Priority",
}
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PF Donor Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global styles ──────────────────────────────────────────────────────────────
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

## troubleshooting
@st.cache_data
def load_allocation():
    """
    Load ZIP / county / state allocation CSVs produced by allocation_geographic.py.
    Normalises column names to a unified schema used throughout the dashboard:
      allocation_category, state, county, wealth_pca_0_100, donation_density_per_1k_hh
    """
    allocation_by_zip_table = get_table(engine, "allocation_by_zip")
    #run ranking algo.
    from allocation_opportunity_rank import ao_main
    df_zip, df_county, df_state = ao_main(allocation_by_zip_table)
    
    return df_zip, df_county, df_state
    
    
    '''
    # ── Unified rename map (handles both present and absent columns safely) ──
    def _norm(df, extra=None):
        remap = {
            "allocation_type"      : "allocation_category",
            "state_code"           : "state",
            "county_name"          : "county",
            "wealth_score"         : "wealth_pca_0_100",
            "donations_per_1k_hh"  : "donation_density_per_1k_hh",
        }
        if extra:
            remap.update(extra)
        df = df.rename(columns={k: v for k, v in remap.items() if k in df.columns})
        return df

    zip_df    = _norm(zip_df)
    county_df = _norm(county_df)
    state_df  = _norm(state_df)
    '''
    # Normalise ZIP to 5-digit string
    zip_df["zip"] = zip_df["zip"].astype(str).str.zfill(5)

    return zip_df, county_df, state_df


@st.cache_data
def load_data():
    #editing here to connect with neon 
    
    #commenting out old data load
    '''
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Could not find '{os.path.basename(DATA_FILE)}'.\n"
            "Make sure valid_donation_us.csv is in the same folder as streamlit_map.py."
        )

    # Same loading pattern as PFAnalysis.py
    df = pd.read_csv(DATA_FILE, dtype={"Zip Code": str})
    ''' 
    
    #accessing data with neon instead
    engine = getengine()
    df = get_table(engine, "donation_table")
    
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


tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs(["Interactive Map", "Donation Data", "Donation Strategy", "Update Data", "Export Data"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB A — Interactive Map 
# ══════════════════════════════════════════════════════════════════════════════
with tab_a:
    st.header("Interactive Map")
    streamlit_map.show_map()

# ══════════════════════════════════════════════════════════════════════════════
# TAB B — Data Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_b:
    st.header("Data")
    
    #since it calls every time (not cached) it will update live
    df_raw = load_data()
    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown("### Filters")
    fc1, fc2, fc3 = st.columns([2, 2, 3])

    with fc1:
        all_years = sorted(df_raw["year"].dropna().unique().astype(int).tolist())
        sel_years = st.multiselect("Year(s)", options=all_years, default=all_years)

    with fc2:
        all_states = sorted(df_raw["state"].dropna().unique().tolist())
        sel_states = st.multiselect("State(s)", options=all_states,
                                    default=[], placeholder="All states")

    with fc3:
        max_slider = float(df_raw["gift_amount"].quantile(0.995))
        sel_range  = st.slider("Donation Amount ($)",
                               min_value=float(df_raw["gift_amount"].min()),
                               max_value=max_slider,
                               value=(float(df_raw["gift_amount"].min()), max_slider),
                               format="$%.0f")

    # Apply filters
    df = df_raw.copy()
    if sel_years:
        df = df[df["year"].isin(sel_years)]
    if sel_states:
        df = df[df["state"].isin(sel_states)]
    df = df[(df["gift_amount"] >= sel_range[0]) & (df["gift_amount"] <= sel_range[1])]

    if df.empty:
        st.warning("No data matches the current filters - try broadening your selection.")
        st.stop()

    st.divider()

    # ── KPIs ─────────────────────────────────────────────────────────────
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

    # ── Time trend ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Donations Over Time</p>', unsafe_allow_html=True)

    # Monthly aggregation — mirrors PFAnalysis.py monthly_trend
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
        # Donation tier donut
        tier_counts = df["donation_tier"].value_counts().sort_index()
        colors_d = ["#37474f", "#546e7a", "#e53935", "#ef5350", "#ef9a9a", "#4fc3f7"]
        fig2, ax2 = plt.subplots(figsize=(4.5, 3.8))
        wedges, texts, autotexts = ax2.pie(
            tier_counts, labels=tier_counts.index,
            autopct="%1.1f%%", startangle=140,
            colors=colors_d[:len(tier_counts)],
            pctdistance=0.78,
            wedgeprops=dict(width=0.55, edgecolor=DARK_BG, linewidth=2)
        )
        for at in autotexts:
            at.set_fontsize(8)
            at.set_color(TEXT)
        for t in texts:
            t.set_fontsize(8)
            t.set_color(TEXT)
        ax2.set_title("Donation Tiers", fontsize=11, pad=10)
        fig2.patch.set_facecolor(DARK_BG)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    peak_month = monthly.loc[monthly["total_amount"].idxmax(), "month_ts"].strftime("%B %Y")
    st.markdown(f"""
    <div class="insight-box">
      Insight: Peak fundraising month was <strong>{peak_month}</strong>.
      Median gift (<strong>${median_gift:,.0f}</strong>) is well below the average
      (<strong>${avg_gift:,.0f}</strong>) — a small number of large donors drive total volume.
      Repeat donor rate: <strong>{repeat_rate:.1%}</strong>.
    </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Histogram — mirrors PFAnalysis.py plt.hist(df['gift_amount'], bins=50) ─
    st.markdown('<p class="section-header">Donation Distribution</p>', unsafe_allow_html=True)

    hc1, hc2 = st.columns([3, 1])
    with hc2:
        log_scale = st.toggle("Log scale", value=True)
        n_bins    = st.slider("Bins", 20, 100, 50)

    with hc1:
        clip_data = df["gift_amount"].clip(upper=df["gift_amount"].quantile(0.99))
        fig3, ax3 = plt.subplots(figsize=(8, 4))

        if log_scale:
            log_data = np.log10(clip_data[clip_data > 0])
            ax3.hist(log_data, bins=n_bins, color=RED,
                     edgecolor=DARK_BG, linewidth=0.4, alpha=0.85)
            tick_vals   = [2, 3, 4, 5, 6, 7]
            valid_ticks = [t for t in tick_vals
                           if log_data.min() <= t <= log_data.max()]
            ax3.set_xticks(valid_ticks)
            ax3.set_xticklabels([f"$10^{t}" for t in valid_ticks])
            ax3.set_xlabel("Gift Amount (log10 scale)")
        else:
            ax3.hist(clip_data, bins=n_bins, color=RED,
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



    st.divider()

    # ── Donor concentration (Pareto) — from PFAnalysis.py ────────────────────
    st.markdown('<p class="section-header">Donor Concentration</p>', unsafe_allow_html=True)

    donor_summary = df.groupby("constituent_id").agg(
        num_donations=("gift_amount", "count"),
        total_given=("gift_amount", "sum"),
        avg_gift=("gift_amount", "mean")
    ).sort_values("total_given", ascending=False)

    donor_summary["cumulative_revenue"] = donor_summary["total_given"].cumsum()
    donor_summary["cum_percent"] = (
        donor_summary["cumulative_revenue"] / donor_summary["total_given"].sum()
    )
    donor_summary["donor_rank_pct"] = (
        np.arange(1, len(donor_summary) + 1) / len(donor_summary)
    )

    dc1, dc2 = st.columns([2, 1])

    with dc1:
        fig5, ax5 = plt.subplots(figsize=(7, 3.8))
        ax5.plot(donor_summary["donor_rank_pct"] * 100,
                 donor_summary["cum_percent"] * 100,
                 color=RED, linewidth=2)
        ax5.axhline(80, color=ACCENT, linewidth=1,
                    linestyle="--", alpha=0.7, label="80% of revenue")
        ax5.axvline(20, color="#ffd54f", linewidth=1,
                    linestyle="--", alpha=0.7, label="Top 20% of donors")
        ax5.set_xlabel("Cumulative % of Donors")
        ax5.set_ylabel("Cumulative % of Revenue")
        ax5.set_title("Donor Concentration (Pareto Curve)")
        ax5.legend(fontsize=8)
        ax5.grid(linewidth=0.4)
        ax5.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig5, use_container_width=True)
        plt.close()

    with dc2:
        top1_rev  = donor_summary[
            donor_summary["donor_rank_pct"] <= 0.01]["total_given"].sum()
        top10_rev = donor_summary[
            donor_summary["donor_rank_pct"] <= 0.10]["total_given"].sum()
        total_rev = donor_summary["total_given"].sum()
        st.metric("Top 1% of donors",  f"{top1_rev/total_rev:.1%} of revenue")
        st.metric("Top 10% of donors", f"{top10_rev/total_rev:.1%} of revenue")
        st.metric("Repeat donor rate", f"{repeat_rate:.1%}")

    st.divider()

    # ── Interactive data table ────────────────────────────────────────────────
    st.markdown('<p class="section-header">Explore the Data</p>', unsafe_allow_html=True)

    search_zip = st.text_input("Filter by ZIP (starts with...)",
                               max_chars=5, placeholder="e.g. 100")
    table_df = df.copy()
    if search_zip:
        table_df = table_df[table_df["zip_code"].str.startswith(search_zip)]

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

    csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered data as CSV",
        data=csv_bytes,
        file_name="pf_donations_filtered.csv",
        mime="text/csv",
    )

    st.divider()

    # ── Key findings ──────────────────────────────────────────────────────────
    top_state_name = state_summary.index[0]
    top_state_val  = state_summary.iloc[0]["total_donations"]
    top_zip_name   = zip_summary.index[0]
    top_zip_val    = zip_summary.iloc[0]["total_donations"]
    pct_under500   = (df["gift_amount"] < 500).mean() * 100

    st.markdown(f"""
    <div class="insight-box">
      <strong>Key Findings</strong><br><br>
      <strong>{top_state_name}</strong> leads all states with
      <strong>${top_state_val/1e6:.1f}M</strong> raised across
      <strong>{int(state_summary.iloc[0]['num_donations']):,}</strong> gifts.<br>
      ZIP code <strong>{top_zip_name}</strong> is the top contributing ZIP at
      <strong>${top_zip_val:,.0f}</strong> total.<br>
      <strong>{pct_under500:.0f}%</strong> of gifts are under $500 —
      high-volume, lower-dollar giving forms the backbone of the donor base.<br>
      The dataset spans <strong>{int(df['year'].min())}–{int(df['year'].max())}</strong>
      with <strong>{num_gifts:,}</strong> gifts from
      <strong>{unique_donors:,}</strong> unique donors.
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB C — Strategy 
# ══════════════════════════════════════════════════════════════════════════════


with tab_c:
    st.header("Strategy")
    
        #access the three data tables --> then calculate the rank of each of them 
        #display the 3 ranked tables
        #have the ability to search throughout by state in state, county in county, and zip in zip
    zip_df, county_df, state_df = load_allocation()
    
    st.subheader("Zip Codes Ranked")
    st.dataframe(zip_df)
    
    st.subheader("Counties Ranked")
    st.dataframe(county_df)
    
    st.subheader("States Ranked")
    st.dataframe(state_df)
        
        
        
        
    
    
# ══════════════════════════════════════════════════════════════════════════════
# TAB D — Updating Data
# ══════════════════════════════════════════════════════════════════════════════


with tab_d:
    #updating data / prompting
    
    st.header("Updating Data")
    st.markdown('### NOTE: It is recommended to backup data immediately after uploading')
    option = st.radio("Choose a Data Source to Update",
                      ['Donations', 'Moving Day Events', 'Census Wealth Data', 'Data Backup'])
    
    #button 
    if option != "Data Backup":
        st.session_state.step1_clicked = False
        st.session_state.step2_clicked = False
        st.session_state.step3_clicked = False
    
    if option == "Donations":
        st.subheader("Add New Donations")
        
        #instructions
        doc_url = "https://docs.google.com/document/d/1CkC4BRBXaLmezn4bSRgH4yAzmr82E-ZqJOF1E_VK5RA/edit?tab=t.7zppexdivll4"
        st.link_button("Instructions + Example File", doc_url)
        #file drop
        st.markdown('##### File Drop')
        donation_file = st.file_uploader("Upload New Donation Data", type = ["csv"])
        
        if st.button("Update Neon Database"):
            if donation_file:
                
                #conversion to correct format (use clean_donation_data.py)
                #imports
                from neon_functions import update_donation_table
                #access zipcode table + chapters
                zip_df = get_table(engine, "all_zipcodes_table")
                chap_df = get_table(engine, "chapters_regions_table")
                
                #script to clean given df
                from clean_donation_data import us_mainland_data_only
                new_df = us_mainland_data_only(donation_file, zip_df, chap_df)
                
                
                #combine new + existing
                did_update = update_donation_table(engine, "donation_table", new_df)
                if did_update:
                    
                    
                    from allocation_xgboost import xgb_main
                    from allocation_geographic import ag_main
                    #update target metric
                    gap_df = xgb_main()
                    wt = get_table(engine, "wealth_table")
                    dt = get_table(engine, "donation_table")
                    worked = ag_main(gap_df, wt, dt)
                    if worked:
                        st.success("Database updated successfully!")
                        st.session_state.donation_version += 1
                        #display the first 10 rows of our wealth dataset
                        st.markdown('##### Preview of Donation Table in Neon')
                        dt = "donation_table"
                        temp_df = pd.read_sql(f"SELECT * FROM {dt} LIMIT 25", engine)
                        st.dataframe(temp_df)
                    else:
                        st.error("Problem in updating target metric script")
                    
                    
                else:
                    st.error("Database NOT updated -- check file format")
            else:
                st.error("Please upload a new donation file before updating.")
            
        
    elif option == "Moving Day Events":
        st.subheader("Add New Moving Day Events")
        
        #csv file --> run cleaning script
        from neon_functions import update_event_table, get_table
        from cleaning_events import clean_events_df
        
        st.markdown('#### Use CSV Drop')
        events_file = st.file_uploader("Upload New Moving Day Events", type = ["csv"])
        
        st.markdown('##### Click Here to Update Neon')
        if st.button("Update Neon Database"):
            if events_file:
                
                #cleaning script of new file
                new_df = clean_events_df(events_file)
                
                #combine new + existing
                did_update = update_event_table(engine, "events_table", new_df)
                if did_update:
                    
                    #TODO 
                    #update target metric
                    gap_df = xgb_main()
                    wt = get_table(engine, "wealth_table")
                    dt = get_table(engine, "donation_table")
                    worked = ag_main(gap_df, wt, dt)
                    if worked:
                    
                        st.success("Database updated successfully!")
                        #display the first 10 rows of our wealth dataset
                        st.markdown('##### Preview of Events Table in Neon')
                        et = "events_table"
                        temp_df = pd.read_sql(f"SELECT * FROM {et} LIMIT 25", engine)
                        st.dataframe(temp_df)
                    else:
                        st.error('Problem in updating target metric script, update failed')
                    
                    
                else:
                    st.error("Database NOT updated -- check file format")
            else:
                st.error("Please update a new events file before updating")
        
        #two options... w/ csv file or by inputting manually
        st.markdown('#### Input New Moving Day Event Manually')
            
        
        
        
    
    elif option == "Census Wealth Data":
        st.subheader("Update Census Wealth Data")
        
        #imports
        from neon_functions import update_wealth_table
        from update_wealth_data import get_edu_df, get_pov_df, get_housing_df, get_income_df
        #import to update wealth_scores_table
        from wealth_pca import wp_main
        
        #Link to Google Document + photo
        doc_url = 'https://docs.google.com/document/d/1CkC4BRBXaLmezn4bSRgH4yAzmr82E-ZqJOF1E_VK5RA/edit?usp=sharing'
        st.link_button("Instructions + Census Table Links", doc_url)
        
        st.markdown('##### File Drops')
        #drop CSV for income
        income_file = st.file_uploader("Upload Income Table (S1901)", type = ["csv"])
        #drop CSV for education
        education_file = st.file_uploader("Upload Education Table (S1501)", type = ["csv"])
        #drop CSV for employment
        employment_file = st.file_uploader("Upload Employment Table (S1701)", type = ["csv"])
        #drop CSV for housing
        housing_file = st.file_uploader("Upload Housing Table (S2503)", type = ["csv"])
        
        #button to upload the neon database + check
        st.markdown('##### Click Here to Update Neon')
        if st.button("Update Neon Database"):
            if all(['income_file', 'education_file', 'employment_file', 'housing_file']):
                #get dataframes from files
                inc_df = get_income_df(income_file)
                edu_df = get_edu_df(education_file)
                pov_df = get_pov_df(employment_file)
                hp_df = get_housing_df(housing_file)
                did_update = update_wealth_table(edu_df, pov_df, hp_df, inc_df, engine)
                if did_update:
                    
                    #updating wealth_scores_table in neon by running pca
                    done = wp_main()
                    if done:
                        st.success("Database updated successfully!")
                    else:
                        st.error("Failed to update wealth_scores_table")
                    
                    #TODO 
                    #update target metric
                    gap_df = xgb_main()
                    wt = get_table(engine, "wealth_table")
                    dt = get_table(engine, "donation_table")
                    worked = ag_main(gap_df, wt, dt)
                    if worked:
                    
                    
                        #success prompt at the very bottom
                    
                        #display the first 10 rows of our wealth dataset
                        st.markdown('##### Preview of Wealth Table in Neon')
                        wealth_table = "wealth_table"
                        temp_df = pd.read_sql(f"SELECT * FROM {wealth_table} LIMIT 25", engine)
                        st.dataframe(temp_df)
                    else:
                        st.error('Problem in updating target metric script, update failed')
                    
                else:
                    st.error("Database NOT updated - check file format")
            else:
                st.error("Please Upload all 4 files before updating.")
        
                   
    elif option == "Data Backup":
        st.subheader('Reseting and Backing Up Data on Neon')
        
        #import all functions from neon_functions
        from neon_functions import backup_donation_table, backup_wealth_table, backup_events_table, backup_all
        from neon_functions import donation_backup_diff, events_backup_diff
        from neon_functions import reset_donation_table, reset_wealth_table, reset_events_table
        option_2 = st.radio("Choose Action", ["Backing Up Data", "Reseting a Table to Previous Backup"])
        
        if option_2 != "Reseting a Table to Previous Backup":
            st.session_state.step1_clicked = False
            st.session_state.step2_clicked = False
            st.session_state.step3_clicked = False
            
        if option_2 == "Backing Up Data":
            
            #donation table
            st.markdown('### Backup Donation Table')
            diff = donation_backup_diff(engine)
            st.write(diff, "more rows in current table")
            if st.button('DONATION BACKUP'):
                temp_df = backup_donation_table(engine, "donation_table")
                st.success("Table Saved")
                st.markdown('#### Preview of Current Donation Table')
                st.dataframe(temp_df)
            
            #events table
            st.markdown('### Backup Events Table')
            diff = events_backup_diff(engine)
            st.write(diff, "more rows in current table")
            if st.button('EVENTS BACKUP'):
                temp_df = backup_events_table(engine, "events_table")
                st.success("Table Saved")
                st.markdown('#### Preview of Current Events Table')
                st.dataframe(temp_df)
            
            #wealth table
            st.markdown('### Backup Wealth Table')
            if st.button('WEALTH BACKUP'):
                temp_df = backup_wealth_table(engine, "wealth_table")
                st.success("Table Saved")
                st.markdown('#### Preview of Current Wealth Table')
                st.dataframe(temp_df)
                
            #backup all
            st.markdown('### Backup ALL Tables')
            st.write('Only perform complete backup if changes have been made to ALL three tables')
            if st.button('BACKUP ALL TABLES'):
                don_temp, eve_temp, wea_temp = backup_all(engine)
                st.success("Tables Successfully Backed Up")
                st.markdown('#### Donation Table Preview')
                st.dataframe(don_temp.iloc[:10])
                
                st.markdown('#### Wealth Table Preview')
                st.dataframe(wea_temp.iloc[:10])
                
                st.markdown('#### Events Table Preview')
                st.dataframe(eve_temp.iloc[:10])
        
        elif option_2 == "Reseting a Table to Previous Backup":
            
            st.markdown('### NOTE: Reseting Table to Previous Backup Will DELETE any unsaved data in tables')
            st.markdown('#### If there are no backups, will revert to original files from 5/1/2026')
            
            #import xgboost gap analysis
            from allocation_xgboost import xgb_main
            from allocation_geographic import ag_main
            
            #donation reset
            st.markdown('### Reset Donation Table')
            diff = donation_backup_diff(engine)
            st.write(diff, "more rows in current table")
            #implementing button
            if "step1_clicked" not in st.session_state:
                st.session_state.step1_clicked = False
            if st.button("Reset Donation Table"):
                st.session_state.step1_clicked = True
            if st.session_state.step1_clicked:
                st.warning("Are you sure you would like to reset?")
                if st.button("RESET DONATION TABLE"):
                    temp_sub = reset_donation_table(engine, "donations_backup")
                    
                   
                    #update target metric
                    gap_df = xgb_main()
                    wt = get_table(engine, "wealth_table")
                    dt = get_table(engine, "donation_table")
                    worked = ag_main(gap_df, wt, dt)
                    if worked:
                    
                    
                    
                        st.success("Table Reset")
                        st.dataframe(temp_sub)
                    else:
                        st.error('Problem in updating target metric script, update failed')
                
            
            #events reset
            st.markdown('### Reset Events Table')
            diff2 = events_backup_diff(engine)
            st.write(diff2, "more rows in current table")
            if "step2_clicked" not in st.session_state:
                st.session_state.step2_clicked = False
            if st.button("Reset Events Table"):
                st.session_state.step2_clicked = True
            if st.session_state.step2_clicked:
                st.warning("Are you sure you would like to reset?")
                if st.button("RESET EVENTS TABLE"):
                    temp_sub = reset_events_table(engine, "events_backup")
                    #update target metric
                    gap_df = xgb_main()
                    wt = get_table(engine, "wealth_table")
                    dt = get_table(engine, "donation_table")
                    worked = ag_main(gap_df, wt, dt)
                    if worked:
                    
                    
                    
                        st.success("Table Reset")
                        st.dataframe(temp_sub)
                    else:
                        st.error('Problem in updating target metric script, update failed')
                    
                    
                    
            #wealth reset
            st.markdown('### Reset Wealth Table')
            if st.button("Reset Wealth Table"):
                st.session_state.step3_clicked = True
            if st.session_state.step3_clicked:
                st.warning("Are you sure you would like to reset?")
                if st.button("RESET WEALTH TABLE"):
                    temp_sub = reset_wealth_table(engine, "wealth_backup")
                    
                    #reseting wealth_scores data to a previous version
                    from wealth_pca import wp_main
                    done = wp_main()
                    if done:
                        
                        #update target metric
                        gap_df = xgb_main()
                        wt = get_table(engine, "wealth_table")
                        dt = get_table(engine, "donation_table")
                        worked = ag_main(gap_df, wt, dt)
                        if worked:
                        
                        
                        
                            st.success("Table Reset")
                            st.dataframe(temp_sub)
                        else:
                            st.error('Problem in updating target metric script, update failed')
                        
                    else:
                        st.error("Failed to update wealth_scores_table")
                    
                    
# ══════════════════════════════════════════════════════════════════════════════
# TAB E — Exporting Data
# ══════════════════════════════════════════════════════════════════════════════

with tab_e:
    #exporting data
    st.header("Exporting Data")
    
    #export each table
    from datetime import datetime
    from neon_functions import get_table
    today = datetime.now().strftime("%Y-%m-%d")
    st.markdown('### Live Tables')
    #donation
    don_df = get_table(engine, "donation_table")
    don_csv = don_df.to_csv(index = False)
    fn = f"donation_table_{today}.csv"
    st.download_button(
        label = "Download Donation CSV",
        data = don_csv,
        file_name = fn,
        mime="text/csv"
    )
    #events
    eve_df = get_table(engine, "events_table")
    eve_csv = eve_df.to_csv(index = False)
    fn2 = f"events_table_{today}.csv"
    st.download_button(
        label = "Download Events CSV",
        data = eve_csv,
        file_name = fn2,
        mime = "text/csv"
        )
      
    st.markdown('### Table Backups')
    #donation
    don2_df = get_table(engine, "donations_backup")
    don2_csv = don2_df.to_csv(index = False)
    fn3 = f"donations_backup_{today}.csv"
    st.download_button(
        label = "Download Donations Backup CSV",
        data = don2_csv,
        file_name = fn3,
        mime="text/csv"
    )
    #events
    eve2_df = get_table(engine, "events_table")
    eve2_csv = eve2_df.to_csv(index = False)
    fn4 = f"events_backup_{today}.csv"
    st.download_button(
        label = "Download Events Backup CSV",
        data = eve_csv,
        file_name = fn4,
        mime = "text/csv"
        )

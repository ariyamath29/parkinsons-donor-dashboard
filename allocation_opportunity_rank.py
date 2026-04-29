"""
allocation_opportunity_rank.py
==============================
Parkinson's Foundation — Donor Intelligence Heatmap Project
------------------------------------------------------------
PURPOSE
    Ranks every ZIP code, county, and state by TOTAL DOLLAR OPPORTUNITY —
    the estimated amount of donations the Parkinson's Foundation is leaving
    on the table given each area's wealth profile.

    This is Option A (greedy ROI ranking): no budget or cost-per-action data
    required.  The ranking assumes equal cost of outreach everywhere, so the
    highest-opportunity areas should be prioritized first.

HOW OPPORTUNITY IS CALCULATED
    At the ZIP level, the XGBoost model produced:
        gap_score = predicted_per_1k_hh − actual_per_1k_hh   ($ per 1,000 HH)

    Multiplying by household count converts this to a total dollar figure:
        total_opportunity_usd = gap_score × (households / 1000)

    A positive value means the Foundation is under-collecting relative to
    what the ZIP's wealth profile predicts.  A negative value means the ZIP
    is already overperforming (giving more than predicted) — these are
    excluded from the opportunity ranking.

    County and state totals are the SUM of ZIP-level opportunities within
    that geography, so they represent the aggregate uncaptured potential.

INPUTS
    outputs/allocation_by_zip.csv  — ZIP-level gap scores + allocation type
                                     (produced by allocation_geographic.py)

OUTPUTS
    outputs/opportunity_rank_zip.csv    — ZIPs ranked by total opportunity
    outputs/opportunity_rank_county.csv — Counties ranked by total opportunity
    outputs/opportunity_rank_state.csv  — States ranked by total opportunity

AUTHOR / DATE
    BioKind Analytics — Spring 2026
"""

import os
import pandas as pd
import numpy as np


# ── File Paths ─────────────────────────────────────────────────────────────────
'''
_HERE      = os.path.dirname(os.path.abspath(__file__))
ZIP_FILE   = os.path.join(_HERE, "outputs", "allocation_by_zip.csv")
OUTPUT_DIR = os.path.join(_HERE, "outputs")
ZIP_OUT    = os.path.join(OUTPUT_DIR, "opportunity_rank_zip.csv")
COUNTY_OUT = os.path.join(OUTPUT_DIR, "opportunity_rank_county.csv")
STATE_OUT  = os.path.join(OUTPUT_DIR, "opportunity_rank_state.csv")
'''


# ── Step 1: Load and Compute ZIP-Level Opportunity ────────────────────────────

def compute_zip_opportunity(df) -> pd.DataFrame:
    """
    Load ZIP-level allocation data and compute total dollar opportunity.

    gap_score here is the XGBoost output: predicted_per_1k_hh − actual_per_1k_hh.
    Multiplying by (households / 1000) converts it to total uncaptured dollars.

    Only ZIPs with a positive gap are included — negative gaps mean the area
    is already overperforming and has no uncaptured opportunity to rank.
    """
    df["zip"] = df["zip"].astype(str).str.zfill(5)

    # Convert gap ($ per 1k HH) to total dollar opportunity
    df["total_opportunity_usd"] = df["gap_score"] * (df["households"] / 1000)

    # Only include strategically relevant ZIPs
    df = df[
        (df["total_opportunity_usd"] > 0) &
        (df["allocation_type"].isin(["short_term", "long_term"]))
    ].copy()

    return df


# ── Step 2: Rank ZIPs ─────────────────────────────────────────────────────────

def rank_zips(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank ZIPs by total_opportunity_usd descending.
    Adds a rank column (1 = largest opportunity).
    """
    ranked = df.sort_values("total_opportunity_usd", ascending=False).copy()
    ranked["opportunity_rank"] = range(1, len(ranked) + 1)

    out_cols = [
        "opportunity_rank",
        "zip", "state_code", "county_name",
        "allocation_type",
        "households",
        "wealth_pca_0_100", "wealth_rank",
        "donations_per_1k_hh", "donation_rank",
        "gap_score",
        "total_opportunity_usd",
        "total_donations",
    ]
    return ranked[out_cols]


# ── Step 3: Aggregate and Rank Counties ───────────────────────────────────────

def rank_counties(zip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate ZIP-level opportunities to county level.

    total_opportunity_usd = sum of ZIP opportunities in the county.
    wealth_score          = household-weighted mean wealth score.
    dominant_type         = the allocation category held by the most ZIPs.
    """
    valid = zip_df.dropna(subset=["state_code", "county_name"]).copy()

    county = (
        valid.groupby(["state_code", "county_name"])
        .apply(lambda g: pd.Series({
            "total_opportunity_usd": g["total_opportunity_usd"].sum(),
            "total_households"     : g["households"].sum(),
            "total_donations"      : g["total_donations"].sum(),
            "wealth_score"         : np.average(
                                         g["wealth_pca_0_100"],
                                         weights=g["households"]
                                     ),
            "n_zips"               : len(g),
            "dominant_type"        : g["allocation_type"].mode().iloc[0],
        }))
        .reset_index()
    )

    county["geography"] = county["county_name"] + " County, " + county["state_code"]
    county = county.sort_values("total_opportunity_usd", ascending=False)
    county["opportunity_rank"] = range(1, len(county) + 1)

    out_cols = [
        "opportunity_rank",
        "geography", "state_code", "county_name",
        "dominant_type",
        "total_households", "total_donations",
        "wealth_score", "n_zips",
        "total_opportunity_usd",
    ]
    return county[out_cols]


# ── Step 4: Aggregate and Rank States ─────────────────────────────────────────

def rank_states(zip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate ZIP-level opportunities to state level.

    total_opportunity_usd = sum of all ZIP opportunities in the state.
    """
    valid = zip_df.dropna(subset=["state_code"]).copy()

    state = (
        valid.groupby("state_code")
        .apply(lambda g: pd.Series({
            "total_opportunity_usd": g["total_opportunity_usd"].sum(),
            "total_households"     : g["households"].sum(),
            "total_donations"      : g["total_donations"].sum(),
            "wealth_score"         : np.average(
                                         g["wealth_pca_0_100"],
                                         weights=g["households"]
                                     ),
            "n_zips"               : len(g),
            "n_counties"           : g["county_name"].nunique(),
            "dominant_type"        : g["allocation_type"].mode().iloc[0],
        }))
        .reset_index()
    )

    state = state.sort_values("total_opportunity_usd", ascending=False)
    state["opportunity_rank"] = range(1, len(state) + 1)

    out_cols = [
        "opportunity_rank",
        "state_code",
        "dominant_type",
        "total_households", "total_donations",
        "wealth_score", "n_zips", "n_counties",
        "total_opportunity_usd",
    ]
    return state[out_cols]


# ── Step 5: Print Summary ─────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, level: str, name_col: str, n: int = 15) -> None:
    total_opp = df["total_opportunity_usd"].sum()
    print(f"\n  {level.upper()} LEVEL — {len(df):,} units with positive opportunity")
    print(f"  Total uncaptured opportunity: ${total_opp:,.0f}")
    print(f"\n  Top {n} by opportunity:")

    display_cols = ["opportunity_rank", name_col, "dominant_type",
                    "total_opportunity_usd", "wealth_score"]
    display_cols = [c for c in display_cols if c in df.columns]

    top = df.head(n)[display_cols].copy()
    top["total_opportunity_usd"] = top["total_opportunity_usd"].map("${:,.0f}".format)
    if "wealth_score" in top.columns:
        top["wealth_score"] = top["wealth_score"].round(1)
    print(top.to_string(index=False))


# ── Main ───────────────────────────────────────────────────────────────────────

def ao_main(zip_df):
    print("=" * 65)
    print("  Opportunity Ranking — ZIP / County / State")
    print("=" * 65)

    # 1. Load and compute ZIP opportunity
    print(f"\n[1] Loading ZIP-level gap scores from allocation_by_zip.csv...")
    zip_df = compute_zip_opportunity(zip_df)
    print(f"    ZIPs with positive opportunity: {len(zip_df):,}")
    print(f"    Total uncaptured opportunity  : ${zip_df['total_opportunity_usd'].sum():,.0f}")

    # 2. Rank ZIPs
    print(f"\n[2] Ranking ZIPs by opportunity size...")
    zip_ranked = rank_zips(zip_df)
    print_summary(zip_ranked, "zip", name_col="zip")

    # 3. Rank counties
    print(f"\n[3] Aggregating to county level...")
    county_ranked = rank_counties(zip_df)
    print_summary(county_ranked, "county", name_col="geography")

    # 4. Rank states
    print(f"\n[4] Aggregating to state level...")
    state_ranked = rank_states(zip_df)
    print_summary(state_ranked, "state", name_col="state_code")

    # 5. Save
    print(f"\n[5] Saving outputs...")
    return zip_ranked, county_ranked, state_ranked

if __name__ == "__main__":
    df1, df2, df3 = ao_main()
    print(df1.shape)
    print(df1.columns)
    print(df1.head(2))
    print()
    print(df2.shape)
    print(df2.columns)
    print(df2.head(2))
    print()
    print(df3.shape)
    print(df3.columns)
    print(df3.head(2))

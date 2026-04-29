"""
allocation_geographic.py
========================
Parkinson's Foundation — Donor Intelligence Heatmap Project
------------------------------------------------------------
PURPOSE
    Aggregates ZIP-level gap scores (from allocation_xgboost.py) upward to
    county and state levels, then classifies every geographic unit — ZIP,
    county, and state — into one of four allocation categories:

        SHORT-TERM   High wealth AND high existing donations.
                     Donors here are already engaged.  The right action is
                     to hold events and deepen existing relationships NOW.

        LONG-TERM    High wealth AND low existing donations.
                     Wealthy area with no Foundation presence yet.  Requires
                     donor acquisition and cultivation before events will
                     perform.  1–3 year investment horizon.

        OVERPERFORMING  Donations exceed what wealth alone predicts.
                        Strong community loyalty.  Nurture and retain these
                        donors — they punch above their weight.

        LOW PRIORITY Low wealth AND low donations.
                     Limited near-term fundraising potential.

HOW AGGREGATION WORKS
    Each county and state score is a HOUSEHOLD-WEIGHTED average of its
    constituent ZIP scores.  Larger ZIPs (more households) contribute more
    to the county/state score than small ones.

    total_donations at county/state level = sum of actual donations across ZIPs.
    donations_per_1k_hh = total_donations / total_households * 1000.
    wealth_score = weighted mean of wealth_pca_0_100 (weight = num_households).
    gap_score = wealth_rank − donation_rank at each geographic level.

GEOGRAPHIC MAPPING
    ZIP → state and county is resolved using the pgeocode library (GeoNames
    data), which provides 99.6% coverage of the 33,772 ZIPs in our dataset.
    The remaining 0.4% (mostly territories and PO Boxes) are excluded from
    county and state rollups but remain in ZIP-level output.

INPUTS
    outputs/allocation_xgboost_gap.csv  — ZIP-level gap scores (XGBoost model)
    correct_wealth_table.csv            — household counts per ZIP
    valid_donation_us_50states_only.csv — donation records for total $ per ZIP

OUTPUTS
    outputs/allocation_by_zip.csv     — ZIP-level allocation with category
    outputs/allocation_by_county.csv  — county-level aggregation + category
    outputs/allocation_by_state.csv   — state-level aggregation + category

DEPENDENCIES
    pandas, numpy, pgeocode
    Install: pip install pgeocode

AUTHOR / DATE
    BioKind Analytics — Spring 2026
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import sys
import pandas as pd
import numpy as np
from neon_functions import getengine
engine = getengine()

try:
    import pgeocode
except ImportError:
    print("ERROR: pgeocode is not installed.")
    print("Run:  pip install pgeocode")
    sys.exit(1)


# ── File Paths ─────────────────────────────────────────────────────────────────
#commenting out all of the file paths
'''
_HERE          = os.path.dirname(os.path.abspath(__file__))
GAP_FILE       = os.path.join(_HERE, "outputs", "allocation_xgboost_gap.csv")
WEALTH_FILE    = os.path.join(_HERE, "correct_wealth_table.csv")
DONATION_FILE  = os.path.join(_HERE, "valid_donation_us_50states_only.csv")
OUTPUT_DIR     = os.path.join(_HERE, "outputs")
ZIP_OUT        = os.path.join(OUTPUT_DIR, "allocation_by_zip.csv")
COUNTY_OUT     = os.path.join(OUTPUT_DIR, "allocation_by_county.csv")
STATE_OUT      = os.path.join(OUTPUT_DIR, "allocation_by_state.csv")
'''

# ── Allocation Category Thresholds ─────────────────────────────────────────────
#
# These percentile thresholds determine how each geographic unit is classified.
# They are applied WITHIN each geographic level independently — so a state is
# ranked against other states, a county against other counties, etc.
#
# SHORT_TERM  : wealth rank ≥ this AND donation rank ≥ this
# LONG_TERM   : wealth rank ≥ this AND donation rank ≤ LONG_TERM_DONATION_MAX
# OVERPERFOMING: donation rank exceeds wealth rank by at least this margin
#
SHORT_TERM_MIN       = 60   # top 40% on both wealth and donations
LONG_TERM_WEALTH_MIN = 70   # top 30% on wealth ...
LONG_TERM_DON_MAX    = 40   # ... but bottom 40% on donations
OVERPERFORM_MARGIN   = 20   # donation rank exceeds wealth rank by 20+ points


# ── Step 1: Load Data ──────────────────────────────────────────────────────────

def load_zip_gap(gap_df) -> pd.DataFrame:
    """Load XGBoost ZIP-level gap scores."""
    gap_df["zip"] = gap_df["zip"].astype(str).str.zfill(5)
    return gap_df


def load_household_counts(df) -> pd.DataFrame:
    """
    Load household counts from the ACS wealth table.
    Used as weights when aggregating ZIP scores to county/state.
    """
    
    df["zip"] = df["NAME"].str.replace("ZCTA5 ", "", regex=False).str.strip().str.zfill(5)
    df = df[df["zip"].str.match(r"^\d{5}$")].copy()
    return df[["zip", "num_households"]].rename(columns={"num_households": "households"})


def load_donation_totals(df) -> pd.DataFrame:
    """
    Aggregate total donations by ZIP across all years.
    Used alongside household counts to compute donations_per_1k_hh
    at county and state level from raw totals (not averages of averages).
    """
    df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
    df["zip_code"] = df["zip_code"].astype(str).str.zfill(5)
    return (
        df.groupby("zip_code")["gift_amount"]
        .sum()
        .reset_index()
        .rename(columns={"zip_code": "zip", "gift_amount": "total_donations"})
    )


# ── Step 2: Build ZIP → County → State Mapping ─────────────────────────────────

def build_geo_lookup(zips: list) -> pd.DataFrame:
    """
    Use pgeocode (GeoNames data) to map ZIP codes to state and county.
    Returns a DataFrame with columns: zip, state_code, county_name.
    ZIPs not found in GeoNames (0.4% of total) return NaN for state/county.
    """
    print(f"    Querying pgeocode for {len(zips):,} ZIP codes...")
    nomi   = pgeocode.Nominatim("us")
    result = nomi.query_postal_code(zips)

    lookup = pd.DataFrame({
        "zip"        : [str(z).zfill(5) for z in zips],
        "state_code" : result["state_code"].values,
        "county_name": result["county_name"].values,
    })

    matched = lookup["state_code"].notna().sum()
    print(f"    Matched: {matched:,} of {len(lookup):,} ZIPs ({matched/len(lookup)*100:.1f}%)")
    return lookup


# ── Step 3: Classify Allocation Type ──────────────────────────────────────────

def classify(wealth_rank: pd.Series, donation_rank: pd.Series) -> pd.Series:
    """
    Assign each row to one of four allocation categories based on its
    wealth percentile rank and donation percentile rank WITHIN its level.

        SHORT-TERM    wealth_rank ≥ 60  AND  donation_rank ≥ 60
        LONG-TERM     wealth_rank ≥ 70  AND  donation_rank ≤ 40
        OVERPERFORMING donation_rank > wealth_rank + 20
        LOW PRIORITY  everything else

    Note: a unit can qualify for both SHORT-TERM and LONG-TERM simultaneously
    only if thresholds overlap — the priority order is:
    SHORT-TERM > LONG-TERM > OVERPERFORMING > LOW PRIORITY.
    """
    category = pd.Series("low_priority", index=wealth_rank.index)

    overperform = donation_rank > (wealth_rank + OVERPERFORM_MARGIN)
    category[overperform] = "overperforming"

    long_term = (wealth_rank >= LONG_TERM_WEALTH_MIN) & (donation_rank <= LONG_TERM_DON_MAX)
    category[long_term] = "long_term"

    short_term = (wealth_rank >= SHORT_TERM_MIN) & (donation_rank >= SHORT_TERM_MIN)
    category[short_term] = "short_term"

    return category


# ── Step 4: Build ZIP-Level Output ─────────────────────────────────────────────

def build_zip_level(gap_df: pd.DataFrame, hh_df: pd.DataFrame,
                    don_df: pd.DataFrame, geo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich the ZIP-level data with:
      - state_code and county_name (from pgeocode)
      - num_households (from ACS wealth table)
      - total_donations (from donation records)
      - allocation_type classification

    If the XGBoost output includes a predicted_category column, that ML-derived
    category is used as allocation_type.  For any ZIPs where the model did not
    produce a prediction, the rule-based classify() is used as a fallback.
    """
    # Drop total_donations from gap_df to avoid column conflict — don_df is
    # the authoritative source for donation totals.
    gap_clean = gap_df.drop(columns=["total_donations"], errors="ignore")

    df = gap_clean.merge(geo_df, on="zip", how="left")
    df = df.merge(hh_df,         on="zip", how="left")
    df = df.merge(don_df,        on="zip", how="left")

    df["total_donations"] = df["total_donations"].fillna(0)
    df["households"]      = df["households"].fillna(0)

    hh = df["households"].replace(0, np.nan)
    df["donations_per_1k_hh"] = df["total_donations"] / hh * 1000
    df["donations_per_1k_hh"] = df["donations_per_1k_hh"].fillna(0)

    df["wealth_rank"]   = df["wealth_pca_0_100"].rank(pct=True) * 100
    df["donation_rank"] = df["donations_per_1k_hh"].rank(pct=True) * 100

    # Gap score: positive = wealthier than donation density implies (opportunity).
    # Still computed as a reference metric even though the category now comes from ML.
    df["gap_score"] = df["wealth_rank"] - df["donation_rank"]

    # Use the XGBoost predicted category where available; fall back to
    # rule-based classify() for any ZIPs the model did not cover.
    rule_based = classify(df["wealth_rank"], df["donation_rank"])
    if "predicted_category" in df.columns and df["predicted_category"].notna().any():
        df["allocation_type"] = df["predicted_category"].fillna(rule_based)
    else:
        df["allocation_type"] = rule_based

    return df


# ── Step 5: Aggregate to County Level ──────────────────────────────────────────

def aggregate_to_county(zip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll up ZIP scores to county level.

    wealth_score = household-weighted mean of wealth_pca_0_100
    donations_per_1k_hh = total_donations / total_households * 1000
                          (computed from raw totals, not averaged)
    gap_score = wealth_rank − donation_rank at county level
    """
    valid = zip_df.dropna(subset=["state_code", "county_name"]).copy()
    valid = valid[valid["households"] > 0]

    county_df = (
        valid.groupby(["state_code", "county_name"])
        .apply(lambda g: pd.Series({
            "total_households"  : g["households"].sum(),
            "total_donations"   : g["total_donations"].sum(),
            "wealth_score"      : np.average(g["wealth_pca_0_100"],
                                             weights=g["households"]),
            "n_zips"            : len(g),
            "n_zips_with_donations": (g["total_donations"] > 0).sum(),
            "avg_confidence"    : g["prediction_confidence"].mean()
                                  if "prediction_confidence" in g.columns else np.nan,
        }))
        .reset_index()
    )

    hh = county_df["total_households"].replace(0, np.nan)
    county_df["donations_per_1k_hh"] = county_df["total_donations"] / hh * 1000
    county_df["donations_per_1k_hh"] = county_df["donations_per_1k_hh"].fillna(0)

    county_df["wealth_rank"]   = county_df["wealth_score"].rank(pct=True) * 100
    county_df["donation_rank"] = county_df["donations_per_1k_hh"].rank(pct=True) * 100
    county_df["gap_score"]     = county_df["wealth_rank"] - county_df["donation_rank"]

    county_df["allocation_type"] = classify(county_df["wealth_rank"],
                                            county_df["donation_rank"])

    county_df["geography"] = (county_df["county_name"] + " County, "
                              + county_df["state_code"])

    return county_df.sort_values("gap_score", ascending=False)


# ── Step 6: Aggregate to State Level ──────────────────────────────────────────

def aggregate_to_state(zip_df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll up ZIP scores to state level using the same weighted approach.
    """
    valid = zip_df.dropna(subset=["state_code"]).copy()
    valid = valid[valid["households"] > 0]

    state_df = (
        valid.groupby("state_code")
        .apply(lambda g: pd.Series({
            "total_households"     : g["households"].sum(),
            "total_donations"      : g["total_donations"].sum(),
            "wealth_score"         : np.average(g["wealth_pca_0_100"],
                                                weights=g["households"]),
            "n_zips"               : len(g),
            "n_zips_with_donations": (g["total_donations"] > 0).sum(),
            "n_counties"           : g["county_name"].nunique(),
            "avg_confidence"       : g["prediction_confidence"].mean()
                                     if "prediction_confidence" in g.columns else np.nan,
        }))
        .reset_index()
    )

    hh = state_df["total_households"].replace(0, np.nan)
    state_df["donations_per_1k_hh"] = state_df["total_donations"] / hh * 1000
    state_df["donations_per_1k_hh"] = state_df["donations_per_1k_hh"].fillna(0)

    state_df["wealth_rank"]   = state_df["wealth_score"].rank(pct=True) * 100
    state_df["donation_rank"] = state_df["donations_per_1k_hh"].rank(pct=True) * 100
    state_df["gap_score"]     = state_df["wealth_rank"] - state_df["donation_rank"]

    state_df["allocation_type"] = classify(state_df["wealth_rank"],
                                           state_df["donation_rank"])

    return state_df.sort_values("gap_score", ascending=False)


# ── Step 7: Print Summary ──────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, level: str) -> None:
    """Print allocation category counts and top entries for a given level."""
    counts = df["allocation_type"].value_counts()
    total  = len(df)

    print(f"\n  {level.upper()} LEVEL — {total:,} units")
    print(f"  {'Category':<20} {'Count':>8}  {'Share':>8}")
    print(f"  {'-'*40}")
    for cat in ["short_term", "long_term", "overperforming", "low_priority"]:
        n = counts.get(cat, 0)
        print(f"  {cat:<20} {n:>8,}  {n/total:>7.1%}")

    name_col = "geography" if "geography" in df.columns else \
               "state_code" if "state_code" in df.columns else "zip"

    print(f"\n  Top 10 SHORT-TERM (hold events now):")
    top_st = df[df["allocation_type"] == "short_term"].nlargest(10, "donation_rank")
    if not top_st.empty:
        print(top_st[[name_col, "wealth_score" if "wealth_score" in df.columns
                      else "wealth_pca_0_100",
                      "wealth_rank", "donation_rank", "total_donations"]].to_string(index=False))

    print(f"\n  Top 10 LONG-TERM (build presence first):")
    top_lt = df[df["allocation_type"] == "long_term"].nlargest(10, "gap_score")
    if not top_lt.empty:
        print(top_lt[[name_col, "wealth_score" if "wealth_score" in df.columns
                      else "wealth_pca_0_100",
                      "wealth_rank", "donation_rank", "gap_score"]].to_string(index=False))


# ── Main ───────────────────────────────────────────────────────────────────────

def ag_main(xgb_df, wealth_df, don_df):
    print("=" * 65)
    print("  Geographic Allocation — ZIP / County / State")
    print("=" * 65)
    #import neon functions
    # 1. Load data
    print("\n[1] Loading data...")
    '''
    gap_df = load_zip_gap(GAP_FILE)
    hh_df  = load_household_counts(WEALTH_FILE)
    don_df = load_donation_totals(DONATION_FILE)
    '''
    #replace file path with neon tables and gap_df
    gap_df = load_zip_gap(xgb_df)
    hh_df = load_household_counts(wealth_df)
    don_df = load_donation_totals(don_df)
    
    print(f"    ZIP gap scores  : {len(gap_df):,} ZIPs")
    print(f"    Household counts: {len(hh_df):,} ZIPs")
    print(f"    Donation totals : {len(don_df):,} ZIPs with donations")

    # 2. Build geographic lookup
    print("\n[2] Building ZIP → state/county mapping...")
    geo_df = build_geo_lookup(gap_df["zip"].tolist())

    # 3. ZIP level
    print("\n[3] Building ZIP-level allocation...")
    zip_df = build_zip_level(gap_df, hh_df, don_df, geo_df)
    print_summary(zip_df, "zip")

    # 4. County level
    print("\n[4] Aggregating to county level...")
    county_df = aggregate_to_county(zip_df)
    print_summary(county_df, "county")

    # 5. State level
    print("\n[5] Aggregating to state level...")
    state_df = aggregate_to_state(zip_df)
    print_summary(state_df, "state")

    # 6. Save
    #commenting out old system for saving files
    print("\n[6] Saving outputs...")
    #os.makedirs(OUTPUT_DIR, exist_ok=True)

    zip_out_cols = [
        "zip", "state_code", "county_name",
        "wealth_pca_0_100", "wealth_rank",
        "total_donations", "donations_per_1k_hh", "donation_rank",
        "gap_score", "allocation_type", "predicted_category",
        "prediction_confidence", "households",
    ]
    #zip_df[zip_out_cols].to_csv(ZIP_OUT, index=False)
   # print(f"    ZIP    → {ZIP_OUT}")

    #county_df.to_csv(COUNTY_OUT, index=False)
    #print(f"    County → {COUNTY_OUT}")

    #state_df.to_csv(STATE_OUT, index=False)
    #print(f"    State  → {STATE_OUT}")
    #saving by updating / creating neon tables
    out_zip = zip_df[zip_out_cols]
    try:
        #adding to neon tables
        
        out_zip.to_sql("allocation_by_zip", engine, if_exists = "replace", index = False)
        #temporarily just print out stats to test
        return True
        '''
        print("by Zip")
        print(out_zip.shape)
        print(out_zip.columns)
        print(out_zip.head(2))
        print()
        print("by county")
        print(county_df.shape)
        print(county_df.columns)
        print(county_df.head(2))
        print()
        print('by state')
        print(state_df.shape)
        print(state_df.columns)
        print(state_df.head(2))
        return True
        '''
    except Exception as e:
        print(e)
        return False
    

if __name__ == "__main__":
    '''
    gap_df = pd.read_csv('/Users/emersonfrost/Desktop/bkind/spring_2026/ParkinsonsPT2/allocation_xgboost_gap.csv')
    gap_df["zip"] = gap_df["zip"].astype(str).str.zfill(5) 
    
    worked = ag_main(gap_df)
    '''

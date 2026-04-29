"""
wealth_pca.py
=============
Parkinson's Foundation — Donor Intelligence Heatmap Project
------------------------------------------------------------
PURPOSE
    Constructs a data-driven Wealth Index for every U.S. ZIP code (ZCTA)
    using Principal Component Analysis (PCA) on American Community Survey
    (ACS) 5-Year Estimates, 2024 release.

    The resulting score — `wealth_pca_0_100` — replaces the earlier
    equal-weighted z-score composite (`wealthiness_0_100`) with a score
    whose weights are determined by the data itself rather than assumed
    to be equal.  Higher scores indicate wealthier ZIP codes.

WHY PCA?
    The ACS features used here are all measuring the same underlying
    concept (wealth) from different angles, so they are highly correlated.
    PCA finds the single linear combination (the first principal component,
    PC1) that captures the most variance across all ZIP codes simultaneously.
    The contribution of each feature to PC1 — its "loading" — becomes the
    data-driven weight in the composite index.

    Importantly, this step uses ONLY the ACS wealth data.  Donation data
    is deliberately excluded so the index measures true wealth potential,
    not past giving behavior.  Donation-based modeling is handled
    separately in Step 2 (allocation / opportunity scoring).

INPUT
    correct_wealth_table.csv
        ACS income, education, housing, and poverty data at the ZIP/ZCTA
        level.  33,772 ZIP codes, 34 columns.  Source: Census Bureau
        ACSST5Y2024.S1901.

OUTPUT
    outputs/wealth_pca_scores.csv
        One row per ZIP code containing:
          - zip                : 5-digit ZIP code
          - wealth_pca_0_100   : PCA-based wealth score scaled 0–100
          - pca_raw_score      : unscaled PC1 value (for reference)

    A summary report is printed to the console describing explained
    variance and the loading of each feature on PC1.

DEPENDENCIES
    pandas, numpy, scikit-learn

AUTHOR / DATE
    BioKind Analytics — Spring 2026
"""

# ── Imports ────────────────────────────────────────────────────────────────────


#commented out old file paths
'''
_HERE        = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE   = os.path.join(_HERE, "correct_wealth_table.csv")
OUTPUT_DIR   = os.path.join(_HERE, "outputs")
OUTPUT_FILE  = os.path.join(OUTPUT_DIR, "wealth_pca_scores.csv")

# The existing wealth file (produced by prior work) that already contains
# region/chapter assignments and the old z-score wealthiness columns.
# The PCA score will be merged in and the updated file saved alongside it.
EXISTING_WEALTH_FILE = os.path.join(OUTPUT_DIR, "wealth_with_regions_and_wealthiness.csv")
MERGED_OUTPUT_FILE   = os.path.join(OUTPUT_DIR, "wealth_with_pca_score.csv")
'''


# ── Feature Definitions ────────────────────────────────────────────────────────
#
# These are the ACS variables we consider meaningful indicators of ZIP-level
# wealth.  Each group is listed separately so stakeholders can see exactly
# what dimensions of wealth the index captures.
#
# All features are standardized (zero mean, unit variance) before PCA so
# that features measured in dollars do not dominate features measured as
# percentages or fractions simply because of their scale.
#
# Features deliberately EXCLUDED and why:
#   - num_households          : measures ZIP size, not wealth
#   - median_income_error,
#     mean_income_error       : statistical margins of error, not wealth signals
#   - pop_25_to_34, etc.      : raw population counts — measure size, not wealth
#   - hs_25_to_34, etc.       : high-school completion rates are near-uniform
#                               nationally and add little discrimination
#   - worked_ft, worked_pt    : employment rates conflate age structure with wealth
#

INCOME_DISTRIBUTION_FEATURES = [
    # Percentage of households in each annual income bracket.
    # Together these describe the full shape of the income distribution —
    # a wealthy ZIP will have a right-skewed distribution (large share at top).
    "lt_10_000",          # % of households earning under $10,000
    "10_000_to_15_000",   # % of households earning $10,000 – $14,999
    "15_000_to_25_000",   # % of households earning $15,000 – $24,999
    "25_000_to_35_000",   # % of households earning $25,000 – $34,999
    "35_000_to_50_000",   # % of households earning $35,000 – $49,999
    "50_000_to_75_000",   # % of households earning $50,000 – $74,999
    "75_000_to_100_000",  # % of households earning $75,000 – $99,999
    "100_000_to_150_000", # % of households earning $100,000 – $149,999
    "150_000_to_200_000", # % of households earning $150,000 – $199,999
    "gt_200_000",         # % of households earning $200,000 or more
]

INCOME_CENTRAL_TENDENCY_FEATURES = [
    # Dollar-value summaries of the income distribution.
    # Mean income is sensitive to very high earners (captures ultra-wealth);
    # median income is more robust to outliers (captures typical household).
    # Including both gives the index sensitivity at both the middle and the top.
    "median_income",      # Median household income ($)
    "mean_income",        # Mean household income ($) — skewed upward by top earners
]

EDUCATION_FEATURES = [
    # Fraction of adults with a bachelor's degree or higher, by age group.
    # Education is a strong long-run predictor of household wealth and
    # charitable giving capacity.  Age-stratified rates capture both
    # established wealth (older cohorts) and emerging wealth (younger cohorts).
    "bd_25_to_34",        # Bachelor's degree rate, adults aged 25–34
    "bd_35_to_44",        # Bachelor's degree rate, adults aged 35–44
    "bd_45_to_64",        # Bachelor's degree rate, adults aged 45–64
    "bd_65_plus",         # Bachelor's degree rate, adults aged 65+
]

HOUSING_FEATURES = [
    # Median monthly housing payment (rent or mortgage).
    # Housing costs are a reliable proxy for neighborhood wealth — affluent
    # areas command higher housing prices and therefore higher monthly payments.
    "median_hp_per_month",  # Median housing payment per month ($)
]

POVERTY_FEATURES = [
    # Fraction of the population below poverty thresholds.
    # These are INVERSE wealth indicators — higher poverty means lower wealth.
    # PCA will assign them negative loadings on PC1 (the wealth component).
    "pov_below_50",    # Fraction of population below 50% of the poverty line
    "pov_below_125",   # Fraction of population below 125% of the poverty line
]

# Combined feature list fed into PCA
ALL_FEATURES = (
    INCOME_DISTRIBUTION_FEATURES
    + INCOME_CENTRAL_TENDENCY_FEATURES
    + EDUCATION_FEATURES
    + HOUSING_FEATURES
    + POVERTY_FEATURES
)

# Total: 19 features
TOTAL_FEATURES = len(ALL_FEATURES)

#normal imports
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Helper: extract ZIP from ACS NAME column ───────────────────────────────────
def extract_zip(name_series: pd.Series) -> pd.Series:
    
    """
    The ACS NAME column stores values like 'ZCTA5 90210'.
    This function strips the 'ZCTA5 ' prefix to return a plain 5-digit ZIP.
    """
    return name_series.str.replace("ZCTA5 ", "", regex=False).str.strip().str.zfill(5)


# ── Main ───────────────────────────────────────────────────────────────────────
def wp_main():

    #neon imports
    from neon_functions import get_table, getengine
    try:
        # ── 1. Load data ───────────────────────────────────────────────────────────
        print("=" * 65)
        print("  Parkinson's Foundation — Wealth PCA Index")
        print("=" * 65)
        print("\n[1] Loading data from Wealth Table")
        
        engine = getengine()
        df = get_table(engine, "wealth_table")
        
        df["zip"] = extract_zip(df["NAME"])

        print(f"    Loaded {len(df):,} ZIP codes.")


        # ── 2. Select and validate features ───────────────────────────────────────
        print(f"\n[2] Features selected for PCA ({TOTAL_FEATURES} total):")

        feature_groups = {
            "Income Distribution (10 brackets, % of households)": INCOME_DISTRIBUTION_FEATURES,
            "Income Central Tendency (dollar values)"           : INCOME_CENTRAL_TENDENCY_FEATURES,
            "Education — Bachelor's Degree Rate by Age Group"   : EDUCATION_FEATURES,
            "Housing Cost"                                      : HOUSING_FEATURES,
            "Poverty Rate (inverse wealth indicators)"          : POVERTY_FEATURES,
        }
        
        for group_name, features in feature_groups.items():
            print(f"\n    {group_name}:")
            for f in features:
                print(f"      - {f}")

        X = df[ALL_FEATURES].copy()

        # Check for missing values
        missing = X.isnull().sum().sum()
        if missing > 0:
            print(f"\n    WARNING: {missing} missing values found — rows with missing "
                  f"values will be dropped before PCA.")
            X = X.dropna()
            df = df.loc[X.index]
        else:
            print(f"\n    No missing values detected across all {TOTAL_FEATURES} features.")


        # ── 3. Standardize features ───────────────────────────────────────────────
        #
        # Standardization is required before PCA.  Without it, features measured
        # in large units (e.g. median_income in dollars ~$60,000) would dominate
        # features measured as small fractions (e.g. bd_65_plus ~0.15) simply
        # because of their numerical scale, not their true importance.
        #
        print("\n[3] Standardizing features (zero mean, unit variance)...")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)


        # ── 4. Fit PCA ────────────────────────────────────────────────────────────
        print("\n[4] Fitting PCA...")

        pca = PCA()
        pca.fit(X_scaled)

        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        print("\n    Explained variance by principal component:")
        print(f"    {'Component':<12} {'Variance Explained':>20} {'Cumulative':>12}")
        print(f"    {'-'*46}")
        for i, (ev, cv) in enumerate(zip(explained_variance[:8], cumulative_variance[:8])):
            marker = "  <-- Wealth Index (PC1)" if i == 0 else ""
            print(f"    PC{i+1:<10} {ev:>19.1%} {cv:>11.1%}{marker}")


        # ── 5. Interpret PC1 loadings ─────────────────────────────────────────────
        #
        # PC1 loadings tell us how much each feature contributes to the first
        # principal component.  We expect:
        #   POSITIVE loadings: gt_200_000, median_income, mean_income, bd_*, median_hp_per_month
        #   NEGATIVE loadings: lt_10_000, low income brackets, pov_below_50, pov_below_125
        #
        # If poverty features have POSITIVE loadings (meaning PC1 increases with
        # poverty), the component is pointing in the wrong direction and we negate it.
        #
        print("\n[5] PC1 feature loadings (contribution to the Wealth Index):")

        loadings = pd.Series(pca.components_[0], index=ALL_FEATURES)
        loadings_sorted = loadings.sort_values(ascending=False)

        print(f"\n    {'Feature':<25} {'Loading':>10}  Direction")
        print(f"    {'-'*55}")
        for feat, loading in loadings_sorted.items():
            direction = "(+) wealthier" if loading > 0 else "(-) less wealthy"
            print(f"    {feat:<25} {loading:>10.4f}  {direction}")

        # Orient PC1 so that higher score = wealthier
        # Check: poverty features should load NEGATIVELY on the wealth component
        avg_poverty_loading = loadings[POVERTY_FEATURES].mean()
        if avg_poverty_loading > 0:
            print("\n    NOTE: PC1 is pointing in the inverse direction — negating "
                  "so that higher score = wealthier ZIP.")
            pc1_scores = -pca.transform(X_scaled)[:, 0]
        else:
            print("\n    PC1 orientation confirmed: higher score = wealthier ZIP.")
            pc1_scores = pca.transform(X_scaled)[:, 0]


        # ── 6. Scale to 0–100 ─────────────────────────────────────────────────────
        #
        # Min-max scaling maps the raw PC1 scores onto a 0–100 range for
        # interpretability.  A score of 100 is the wealthiest ZIP in the dataset;
        # a score of 0 is the least wealthy.
        #
        print("\n[6] Scaling PC1 scores to 0–100...")

        score_min = pc1_scores.min()
        score_max = pc1_scores.max()
        wealth_scaled = (pc1_scores - score_min) / (score_max - score_min) * 100

        #create a new dataframe to return (will be added to the neon)
        df["pca_raw_score"]    = pc1_scores
        df["wealth_pca_0_100"] = wealth_scaled
        ws_df = df[['zip', 'pca_raw_score', 'wealth_pca_0_100']].copy()


        # ── 7. Summary statistics ─────────────────────────────────────────────────
        print("\n[7] Wealth Index summary statistics:")
        stats = df["wealth_pca_0_100"].describe()
        print(f"\n    Mean score  : {stats['mean']:.1f}")
        print(f"    Median score: {stats['50%']:.1f}")
        print(f"    Std dev     : {stats['std']:.1f}")
        print(f"    Min score   : {stats['min']:.1f}")
        print(f"    Max score   : {stats['max']:.1f}")

        # Top 10 and bottom 10 ZIPs
        top10 = df.nlargest(10, "wealth_pca_0_100")[["zip", "wealth_pca_0_100", "median_income", "gt_200_000"]]
        bot10 = df.nsmallest(10, "wealth_pca_0_100")[["zip", "wealth_pca_0_100", "median_income", "gt_200_000"]]

        print("\n    Top 10 wealthiest ZIPs:")
        print(top10.to_string(index=False))

        print("\n    Bottom 10 least wealthy ZIPs:")
        print(bot10.to_string(index=False))


        # ── 8. Save output ────────────────────────────────────────────────────────
        '''
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        output_df = df[["zip", "wealth_pca_0_100", "pca_raw_score"]].reset_index(drop=True)
        output_df.to_csv(OUTPUT_FILE, index=False)

        print(f"\n[8] Output saved to: {OUTPUT_FILE}")
        print(f"    Rows written: {len(output_df):,}")
        '''
        #save by pushing the new ws_df to neon --> replace existing
        #FINAL STEP
        try:
            
            ws_df.to_sql("wealth_scores_table", engine, if_exists = "replace", index = False)
            return True
        
        except Exception as e:
            print(e) 
            return False


        # ── 9. Merge PCA score into the existing wealth+regions file ──────────────
        #
        # The existing file (wealth_with_regions_and_wealthiness.csv) already has
        # region/chapter assignments, the old z-score wealthiness columns, and all
        # raw ACS columns.  We join the new PCA score onto it by ZIP so everything
        # stays in one place for downstream use (Step 2 allocation model, the map,
        # and any other analysis).
        #
        # The old `wealthiness_0_100` column is kept alongside `wealth_pca_0_100`
        # so the two scores can be compared side-by-side before fully switching over.
        
        #don't think i need this part here
        #only want to update the external wealth_score_table which is already done
        '''
        print(f"\n[9] Merging PCA score into existing wealth file...")

        if not os.path.exists(EXISTING_WEALTH_FILE):
            print(f"    WARNING: Could not find {EXISTING_WEALTH_FILE}.")
            print(f"    Skipping merge — use {OUTPUT_FILE} directly instead.")
        else:
            existing = pd.read_csv(EXISTING_WEALTH_FILE, low_memory=False)

            # Normalise the zip column in the existing file (may be stored differently)
            existing["zip"] = existing["zip"].astype(str).str.zfill(5)
            output_df["zip"] = output_df["zip"].astype(str).str.zfill(5)

            # Drop old PCA columns if a previous run already added them
            existing = existing.drop(
                columns=[c for c in ["wealth_pca_0_100", "pca_raw_score"] if c in existing.columns]
            )

            merged = existing.merge(
                output_df[["zip", "wealth_pca_0_100", "pca_raw_score"]],
                on="zip",
                how="left",
            )

            matched = merged["wealth_pca_0_100"].notna().sum()
            print(f"    Matched PCA scores for {matched:,} of {len(merged):,} rows.")

            merged.to_csv(MERGED_OUTPUT_FILE, index=False)
            print(f"    Merged file saved to: {MERGED_OUTPUT_FILE}")
            print(f"    Columns in merged file: {len(merged.columns)} "
                  f"(added wealth_pca_0_100 and pca_raw_score)")

        print("\n" + "=" * 65)
        print("  Done.")
        print("=" * 65)
        '''
    except Exception as e:
        print(e)
        return False


if __name__ == "__main__":
    done = wp_main()
    

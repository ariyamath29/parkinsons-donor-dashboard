"""
allocation_xgboost.py
=====================
Parkinson's Foundation — Donor Intelligence Heatmap Project
------------------------------------------------------------
PURPOSE
    Step 2B: XGBoost multi-class classifier for donation allocation.

    Trains a gradient-boosted classifier to predict the ALLOCATION CATEGORY
    for every ZIP code based on its wealth profile alone.  The four categories —
    short_term, long_term, overperforming, low_priority — are defined by the
    same threshold rules used in allocation_geographic.py.

    Because the model learns from wealth features only (not donation history),
    it can assign meaningful categories to ZIPs with sparse or zero donation
    records, where the rule-based approach in allocation_geographic.py would
    default to "low_priority" simply due to missing data.

METHOD
    Features (19 ACS wealth variables + PCA score):
      - Full income bracket distribution (10 features, % of households)
      - Median and mean household income
      - Bachelor's degree rates by age group (4 features)
      - Median monthly housing payment
      - Poverty rates (2 features — inverse wealth signals)
      - wealth_pca_0_100 (composite PCA wealth score from Step 1)

    Target variable (4-class classification):
      short_term      — wealth rank ≥ 60  AND  donation rank ≥ 60
      long_term       — wealth rank ≥ 70  AND  donation rank ≤ 40
      overperforming  — donation rank > wealth rank + 20
      low_priority    — everything else

      Labels are assigned to training ZIPs by applying the same threshold
      rules as allocation_geographic.py (classify()).  XGBoost then learns
      to predict these categories from wealth features alone — enabling
      reliable classification for ZIPs with no or sparse donation history.

    Training strategy:
      - Label ZIPs using rule-based classify() on 2023 donation records
      - Train XGBClassifier on those labelled ZIPs
      - Predict for ALL 33,000+ ZIPs (including those with no donations)
      - Output: predicted_category per ZIP

VALIDATION
    For each Moving Day event city (2024 validation, 2025 test):
      - Aggregate ZIP predicted categories → majority-vote city category
      - Compare predicted category distribution to actual event performance
      - Report classification accuracy vs rule-based labels as reference

INPUTS
    correct_wealth_table.csv            — raw ACS wealth features per ZIP
    outputs/wealth_pca_scores.csv       — PCA wealth score per ZIP (from Step 1)
    valid_donation_us_50states_only.csv — donation records with dates
    Residual_Data_Biokind.csv           — Moving Day event ground truth

OUTPUTS
    outputs/allocation_xgboost_gap.csv  — ZIP-level predicted category,
                                          wealth score, actual donation info
    outputs/validation_xgboost.csv      — city-level validation results
    outputs/xgboost_feature_importance.csv — which features matter most

DEPENDENCIES
    pandas, numpy, scikit-learn, xgboost, scipy
    Install: pip install xgboost scikit-learn

AUTHOR / DATE
    BioKind Analytics — Spring 2026
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
#neon imports

try:
    import xgboost as xgb

except ImportError:
    print("ERROR: xgboost is not installed.")
    print("Run:  pip install xgboost")
    sys.exit(1)


# ── File Paths ─────────────────────────────────────────────────────────────────
#comment old file paths
'''
_HERE           = os.path.dirname(os.path.abspath(__file__))
WEALTH_RAW_FILE = os.path.join(_HERE, "correct_wealth_table.csv")
PCA_SCORE_FILE  = os.path.join(_HERE, "outputs", "wealth_pca_scores.csv")
DONATION_FILE   = os.path.join(_HERE, "valid_donation_us_50states_only.csv")
RESIDUAL_FILE   = os.path.join(_HERE, "Residual_Data_Biokind.csv")
OUTPUT_DIR      = os.path.join(_HERE, "outputs")
GAP_OUTPUT      = os.path.join(OUTPUT_DIR, "allocation_xgboost_gap.csv")
VAL_OUTPUT      = os.path.join(OUTPUT_DIR, "validation_xgboost.csv")
FI_OUTPUT       = os.path.join(OUTPUT_DIR, "xgboost_feature_importance.csv")
'''

# ── Feature List ───────────────────────────────────────────────────────────────
INCOME_BRACKET_FEATURES = [
    "lt_10_000", "10_000_to_15_000", "15_000_to_25_000",
    "25_000_to_35_000", "35_000_to_50_000", "50_000_to_75_000",
    "75_000_to_100_000", "100_000_to_150_000", "150_000_to_200_000",
    "gt_200_000",
]
INCOME_SUMMARY_FEATURES = ["median_income", "mean_income"]
EDUCATION_FEATURES      = ["bd_25_to_34", "bd_35_to_44", "bd_45_to_64", "bd_65_plus"]
HOUSING_FEATURES        = ["median_hp_per_month"]
POVERTY_FEATURES        = ["pov_below_50", "pov_below_125"]
PCA_FEATURE             = ["wealth_pca_0_100"]

ALL_FEATURES = (
    INCOME_BRACKET_FEATURES
    + INCOME_SUMMARY_FEATURES
    + EDUCATION_FEATURES
    + HOUSING_FEATURES
    + POVERTY_FEATURES
    + PCA_FEATURE
)  # 20 features total


# ── Allocation Category Constants ─────────────────────────────────────────────
#
# Must stay in sync with the thresholds in allocation_geographic.py classify().
# Changing them here without changing allocation_geographic.py would cause the
# training labels and the downstream rule-based labels to diverge.
#
SHORT_TERM_MIN       = 60   # top 40% on both wealth and donations
LONG_TERM_WEALTH_MIN = 70   # top 30% on wealth ...
LONG_TERM_DON_MAX    = 40   # ... but bottom 40% on donations
OVERPERFORM_MARGIN   = 20   # donation rank exceeds wealth rank by 20+ points

# Ordered label list — index == integer class used internally by XGBoost.
# Order: most common first so the default (low_priority) gets class 0.
CATEGORY_LABELS = ["low_priority", "long_term", "overperforming", "short_term"]
LABEL_TO_INT    = {label: i for i, label in enumerate(CATEGORY_LABELS)}
INT_TO_LABEL    = {i: label for i, label in enumerate(CATEGORY_LABELS)}


# ── Helper: assign category labels ────────────────────────────────────────────

def assign_category_labels(wealth_rank: pd.Series,
                           donation_rank: pd.Series) -> pd.Series:
    """
    Assign an allocation category to each row using the same priority-ordered
    threshold rules as allocation_geographic.py classify().

    Priority (highest first): short_term > long_term > overperforming > low_priority
    """
    category = pd.Series("low_priority", index=wealth_rank.index)

    overperform = donation_rank > (wealth_rank + OVERPERFORM_MARGIN)
    category[overperform] = "overperforming"

    long_term = (wealth_rank >= LONG_TERM_WEALTH_MIN) & (donation_rank <= LONG_TERM_DON_MAX)
    category[long_term] = "long_term"

    short_term = (wealth_rank >= SHORT_TERM_MIN) & (donation_rank >= SHORT_TERM_MIN)
    category[short_term] = "short_term"

    return category


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_wealth_features() -> pd.DataFrame:
    """
    Load raw ACS features and join the PCA wealth score.
    Extracts the 5-digit ZIP from the ACS NAME column.
    """
    from neon_functions import getengine, get_table
    engine = getengine()
    #edit this pipeline to return merged by drawing directly from neon tables
    raw = get_table(engine, "wealth_table")
    raw["zip"] = raw["NAME"].str.replace("ZCTA5 ", "", regex=False).str.strip().str.zfill(5)
    
    #access neon_wealth_table
    pca = get_table(engine, "wealth_scores_table")
    pca["zip"] = pca["zip"].astype(str).str.zfill(5)

    merged = raw.merge(pca[["zip", "wealth_pca_0_100"]], on="zip", how="left")
    merged = merged[merged["zip"].str.match(r"^\d{5}$")].copy()
    return merged


def load_donations_by_year():
    """
    Load donation records with year parsing.
    Returns:
      - agg_by_zip_year : donations aggregated by (zip, year)
      - raw_df          : full records for city→ZIP lookup in validation
    """
    from neon_functions import getengine, get_table
    engine = getengine()
    #access dataframe using neon instead of local path
    df = get_table(engine, "donation_table")
    df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
    df["zip_code"]  = df["zip_code"].astype(str).str.zfill(5)
    df["gift_date"] = pd.to_datetime(df["gift_date"], errors="coerce")
    df["year"]      = df["gift_date"].dt.year

    agg = (
        df.groupby(["zip_code", "year"])
        .agg(
            total_donations=("gift_amount", "sum"),
            num_gifts=("gift_amount", "count"),
            unique_donors=("constituent_id", "nunique"),
        )
        .reset_index()
    )
    return agg, df


def load_residual() -> pd.DataFrame:
    """Load and clean Moving Day event data."""
    from neon_functions import getengine, get_table
    engine = getengine()
    df = get_table(engine, "events_table")
    
    #cleaning script
    #error could happen here but check later
    df["raised"] = (
        df[" $ Raised "]
        .astype(str)
        .str.replace(r"[\$,\s]", "", regex=True)
    )
    df["raised"] = pd.to_numeric(df["raised"], errors="coerce")
    df["Zip Code"] = (
        df["Zip Code"].astype(str)
        .str.extract(r"(\d{5})")[0]
        .str.zfill(5)
    )
    df["raised_per_participant"] = (
        df["raised"] / df["No. of Participants"].replace(0, np.nan)
    )
    return df


# ── Training Data Preparation ──────────────────────────────────────────────────

def build_training_data(wealth_df: pd.DataFrame,
                        donation_agg: pd.DataFrame,
                        train_year: int) -> pd.DataFrame:
    """
    Join wealth features to donation totals for a specific year and assign
    allocation category labels via the rule-based classify() thresholds.

    Only ZIPs with at least one donation in train_year are included — these
    have reliable donation density estimates for labelling.

    Target: allocation_category (one of the four string labels), encoded as
    an integer for XGBoost via LABEL_TO_INT.
    """
    year_donations = donation_agg[donation_agg["year"] == train_year].copy()
    year_donations = year_donations.rename(columns={"zip_code": "zip"})

    merged = wealth_df.merge(year_donations[["zip", "total_donations"]], on="zip", how="inner")

    hh = merged["num_households"].replace(0, np.nan)
    merged["donations_per_1k_hh"] = merged["total_donations"] / hh * 1000
    merged["donations_per_1k_hh"] = merged["donations_per_1k_hh"].fillna(0)

    # Assign labels using the same rules as allocation_geographic.py
    wealth_rank   = merged["wealth_pca_0_100"].rank(pct=True) * 100
    donation_rank = merged["donations_per_1k_hh"].rank(pct=True) * 100

    merged["allocation_category"] = assign_category_labels(wealth_rank, donation_rank)
    merged["label_int"]           = merged["allocation_category"].map(LABEL_TO_INT)

    return merged.dropna(subset=ALL_FEATURES + ["label_int"])


# ── Model Training ─────────────────────────────────────────────────────────────

def train_classifier(train_df: pd.DataFrame):
    """
    Train an XGBoost multi-class classifier on the labelled training data.

    Uses softmax for multi-class probability output so the model can express
    confidence across all four categories, not just a hard prediction.

    An internal 80/20 train/eval split is used to print training diagnostics.
    The final model is re-fitted on all training data before prediction.
    """
    X = train_df[ALL_FEATURES].values
    y = train_df["label_int"].values.astype(int)

    X_tr, X_ev, y_tr, y_ev = train_test_split(X, y, test_size=0.2,
                                               random_state=42, stratify=y)

    model = xgb.XGBClassifier(
        n_estimators     = 300,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        objective        = "multi:softmax",
        num_class        = len(CATEGORY_LABELS),
        random_state     = 42,
        verbosity        = 0,
        use_label_encoder= False,
        eval_metric      = "mlogloss",
    )
    model.fit(X_tr, y_tr)

    # Evaluation on held-out 20%
    y_pred_ev = model.predict(X_ev)
    acc = accuracy_score(y_ev, y_pred_ev)
    print(f"    Internal eval (20% hold-out):  Accuracy = {acc:.3f}")
    print(f"\n    Classification report (hold-out):")
    label_names = [INT_TO_LABEL[i] for i in sorted(INT_TO_LABEL)]
    print(classification_report(y_ev, y_pred_ev,
                                target_names=label_names,
                                zero_division=0))

    # Re-fit on all data for full-scale prediction
    model.fit(X, y)
    return model


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict_categories(model, wealth_df: pd.DataFrame,
                       donation_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the trained classifier to ALL ZIP codes (including those with zero
    donations) and return a predicted allocation category for each.

    Steps:
      1. Prepare feature matrix for every ZIP that has all 20 features.
      2. Predict integer class → decode back to string category label.
      3. Join actual donation totals (all years combined) for reference.
      4. Compute wealth_rank for downstream use by allocation_geographic.py.
    """
    feature_df = wealth_df[["zip", "num_households"] + ALL_FEATURES].dropna(
        subset=ALL_FEATURES
    ).copy()

    X_all = feature_df[ALL_FEATURES].values
    proba     = model.predict_proba(X_all)          # shape (n_zips, n_classes)
    pred_ints = np.argmax(proba, axis=1).astype(int)
    feature_df["predicted_category"]    = [INT_TO_LABEL[i] for i in pred_ints]
    feature_df["prediction_confidence"] = proba.max(axis=1).round(4)

    # Actual donations aggregated across all years (for reference output)
    actual_all = (
        donation_agg.groupby("zip_code")["total_donations"].sum()
        .reset_index()
        .rename(columns={"zip_code": "zip"})
    )
    merged = feature_df.merge(actual_all, on="zip", how="left")
    merged["total_donations"] = merged["total_donations"].fillna(0)
    merged["has_donations"]   = merged["total_donations"] > 0

    # Wealth rank — carried through for allocation_geographic.py compatibility
    merged["wealth_rank"] = merged["wealth_pca_0_100"].rank(pct=True) * 100

    return merged


# ── Feature Importance ─────────────────────────────────────────────────────────

def report_feature_importance(model) -> pd.DataFrame:
    """
    Extract and display XGBoost feature importances (gain metric).
    High gain = feature is responsible for large reductions in classification error.
    """
    fi = pd.DataFrame({
        "feature"   : ALL_FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\n    Feature importances (gain):")
    print(f"    {'Feature':<25} {'Importance':>12}")
    print(f"    {'-'*40}")
    for _, row in fi.iterrows():
        bar = "█" * int(row["importance"] * 200)
        print(f"    {row['feature']:<25} {row['importance']:>12.4f}  {bar}")

    return fi


# ── Validation ─────────────────────────────────────────────────────────────────

STATE_ABBREV = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY", "District Of Columbia": "DC",
}


def build_city_zip_lookup(donation_raw: pd.DataFrame) -> pd.DataFrame:
    """Build (city, state abbreviation) → ZIP list lookup."""
    df = donation_raw.copy()
    df["state_abbrev"] = df["state"].str.strip().str.title().map(STATE_ABBREV)
    mask = df["state_abbrev"].isna() & (df["state"].str.strip().str.len() == 2)
    df.loc[mask, "state_abbrev"] = df.loc[mask, "state"].str.strip().str.upper()
    return (
        df.groupby(["city", "state_abbrev"])["zip_code"]
        .apply(list)
        .reset_index()
        .rename(columns={"zip_code": "zips"})
    )


def validate(pred_df: pd.DataFrame, donation_raw: pd.DataFrame,
             residual_df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate predicted categories against actual Moving Day event performance.

    For each event city:
      - Find the ZIPs associated with it from donation records.
      - Majority-vote the predicted categories across those ZIPs.
      - Derive the rule-based category from actual donation density as reference.
      - Record actual $ raised per participant.

    Reports the distribution of predicted categories across matched cities and
    the agreement rate between the XGBoost prediction and the rule-based label.
    """
    print("\n  --- Categorical Validation Against Moving Day Events ---")

    city_zip = build_city_zip_lookup(donation_raw)

    # Pre-compute rule-based categories for all ZIPs in pred_df as a reference
    don_agg_all = (
        donation_raw.groupby("zip_code")["gift_amount"].sum()
        .reset_index()
        .rename(columns={"zip_code": "zip", "gift_amount": "total_donations"})
    )
    ref_df = pred_df.merge(don_agg_all, on="zip", how="left")
    ref_df["total_donations"] = ref_df["total_donations_y"].fillna(0) \
        if "total_donations_y" in ref_df.columns \
        else ref_df["total_donations"].fillna(0)
    hh = ref_df["num_households"].replace(0, np.nan)
    ref_df["donations_per_1k_hh"] = ref_df["total_donations"] / hh * 1000
    ref_df["donations_per_1k_hh"] = ref_df["donations_per_1k_hh"].fillna(0)
    ref_df["donation_rank_ref"] = ref_df["donations_per_1k_hh"].rank(pct=True) * 100
    ref_df["rule_category"] = assign_category_labels(
        ref_df["wealth_rank"], ref_df["donation_rank_ref"]
    )

    results = []
    for _, event in residual_df.dropna(subset=["raised", "raised_per_participant"]).iterrows():
        city  = str(event["City"]).strip().lower().rstrip(",")
        state = str(event["State"]).strip().upper()
        year  = event["Event Year"]

        match = city_zip[
            (city_zip["city"].str.lower().str.strip() == city) &
            (city_zip["state_abbrev"].str.upper() == state)
        ]
        if match.empty:
            continue

        zips      = match.iloc[0]["zips"]
        city_data = ref_df[ref_df["zip"].isin(zips)]
        if city_data.empty:
            continue

        # Majority-vote predicted and rule-based categories across city ZIPs
        pred_majority = city_data["predicted_category"].mode().iloc[0]
        rule_majority = city_data["rule_category"].mode().iloc[0]

        results.append({
            "city"                  : event["City"],
            "state"                 : state,
            "year"                  : year,
            "raised"                : event["raised"],
            "raised_per_participant": event["raised_per_participant"],
            "predicted_category"    : pred_majority,
            "rule_category"         : rule_majority,
            "agrees_with_rule"      : pred_majority == rule_majority,
            "n_zips_matched"        : len(city_data),
        })

    val_df = pd.DataFrame(results)

    if len(val_df) < 5:
        print("  Not enough matched cities for meaningful validation.")
        return val_df

    for year_label, year_val in [("2024 (validation)", 2024), ("2025 (test)", 2025)]:
        subset = val_df[val_df["year"] == year_val]
        if len(subset) < 5:
            print(f"\n  {year_label}: fewer than 5 matched events, skipping.")
            continue

        agreement = subset["agrees_with_rule"].mean()
        print(f"\n  {year_label}  ({len(subset)} events matched to ZIP data)")
        print(f"  Agreement with rule-based labels : {agreement:.1%}")
        print(f"\n  Predicted category distribution:")
        dist = subset["predicted_category"].value_counts()
        for cat, count in dist.items():
            print(f"    {cat:<20} {count:>4}  ({count/len(subset):.1%})")

        # Average $ raised per participant by predicted category
        print(f"\n  Avg $ raised per participant by predicted category:")
        avg_perf = (
            subset.groupby("predicted_category")["raised_per_participant"]
            .mean()
            .sort_values(ascending=False)
        )
        for cat, avg in avg_perf.items():
            print(f"    {cat:<20} ${avg:,.0f}")

    return val_df


# ── Main ───────────────────────────────────────────────────────────────────────

def xgb_main():
    #neon imports
    from neon_functions import getengine, get_table
    engine = getengine()
    
    print("=" * 65)
    print("  Step 2B: XGBoost Allocation Classifier")
    print("=" * 65)

    # 1. Load data
    print("\n[1] Loading data...")
    #old files created this way
    '''
    wealth    = load_wealth_features(WEALTH_RAW_FILE, PCA_SCORE_FILE)
    don_agg, don_raw = load_donations_by_year(DONATION_FILE)
    residual  = load_residual(RESIDUAL_FILE)
    '''
    #new file creation using neon functions
    wealth = load_wealth_features()
    don_agg, don_raw = load_donations_by_year() 
    residual = load_residual()
    
    print(f"    Wealth features : {len(wealth):,} ZIPs  ({len(ALL_FEATURES)} features)")
    print(f"    Donation records: {len(don_agg):,} ZIP-year records")
    print(f"    Moving Day events: {len(residual):,}")

    # 2. Build training data (2023 only — labelled by rule-based classify)
    TRAIN_YEAR = 2023
    print(f"\n[2] Building training data from {TRAIN_YEAR} donations...")
    train_df = build_training_data(wealth, don_agg, TRAIN_YEAR)
    print(f"    Training ZIPs (had ≥1 donation in {TRAIN_YEAR}): {len(train_df):,}")
    print(f"    Label distribution:")
    label_counts = train_df["allocation_category"].value_counts()
    for cat, count in label_counts.items():
        print(f"      {cat:<20} {count:>6,}  ({count/len(train_df):.1%})")

    # 3. Train classifier
    print(f"\n[3] Training XGBoost classifier on {len(train_df):,} ZIPs...")
    model = train_classifier(train_df)

    # 4. Feature importance
    print("\n[4] Feature importance:")
    fi_df = report_feature_importance(model)

    # 5. Predict categories for all ZIPs
    print(f"\n[5] Predicting allocation categories for all {len(wealth):,} ZIPs...")
    pred_df = predict_categories(model, wealth, don_agg)

    print(f"\n    Predicted category distribution (all ZIPs):")
    dist = pred_df["predicted_category"].value_counts()
    for cat, count in dist.items():
        print(f"      {cat:<20} {count:>6,}  ({count/len(pred_df):.1%})")

    # 6. Validate against Moving Day events
    val_df = validate(pred_df, don_raw, residual)
    
    # 7. Save outputs --> replace with returning a dataframe
    #dataframe is an input to allocation_geographic.py
    '''
    print(f"\n[6] Saving outputs...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    '''

    out_cols = [
        "zip", "wealth_pca_0_100", "wealth_rank",
        "predicted_category", "prediction_confidence",
        "has_donations", "total_donations",
    ]
    
    #replaces gap output
    out_df = pred_df[out_cols]
    
    '''
    if not val_df.empty:
        val_df.to_csv(VAL_OUTPUT, index=False)
        print(f"    Validation results → {VAL_OUTPUT}")

    fi_df.to_csv(FI_OUTPUT, index=False)
    print(f"    Feature importance → {FI_OUTPUT}")
    '''
    print("\n" + "=" * 65)
    print("  Done.")
    print("=" * 65)
    
    #don't need component analysis or validation results for final model
    return out_df

if __name__ == "__main__":
    out_df = xgb_main()
    
    #testing dataframe
    print(out_df.shape)
    print(out_df.columns)
    print(out_df.head(2))

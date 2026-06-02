"""
setup_demo.py
=============
Creates a local SQLite database with realistic fake data for the
Parkinson's Foundation Donor Dashboard LinkedIn demo.

Run ONCE before launching the app:
    python setup_demo.py

Then start the dashboard:
    python -m streamlit run app.py
"""

import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine

random.seed(42)
np.random.seed(42)

_HERE   = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_HERE, "demo_data.db")

# ── Real chapter/region mapping from project CSV ──────────────────────────────
_chap_csv = pd.read_csv(os.path.join(_HERE, "state_chapter_region.csv"))
CHAPTER_MAP_REAL = {
    row["State"].strip(): (row["Chapters"], row["Regions"])
    for _, row in _chap_csv.iterrows()
}

# States to keep (continental US + DC, no territories)
KEEP_STATES = set(CHAPTER_MAP_REAL.keys()) - {"Alaska", "Hawaii"}

# ── Load uszips.csv — real ZIP→city/county/state/population data ──────────────
print("Loading uszips.csv …")
_zips = pd.read_csv(os.path.join(_HERE, "uszips.csv"), dtype={"zip": str})
_zips["zip"] = _zips["zip"].astype(str).str.zfill(5)
_zips = _zips[_zips["state_name"].isin(KEEP_STATES)].copy()
_zips = _zips[_zips["zcta"] == True].copy()          # only real ZCTA zips
_zips["population"] = _zips["population"].fillna(0)
print(f"  {len(_zips):,} ZIPs across {_zips['state_name'].nunique()} states")

# One representative ZIP per county (most populated) — fills every county on map
_county_rep = (
    _zips.sort_values("population", ascending=False)
    .groupby(["state_name", "county_name"], as_index=False)
    .first()
)
print(f"  {len(_county_rep):,} county-representative ZIPs")

# Also grab the top-25 most populated ZIPs for extra donation density
_top_zips = _zips.nlargest(25, "population")
LOCATIONS_DF = pd.concat([_county_rep, _top_zips]).drop_duplicates(subset="zip").reset_index(drop=True)
print(f"  {len(LOCATIONS_DF):,} total locations for demo data")


def make_donation_table(n=4000):
    """
    Generate n donation records spread across the full US.
    Wealthier / denser ZIP codes receive proportionally more donations.
    """
    start_date = datetime(2022, 1, 1)
    end_date   = datetime(2025, 11, 30)
    date_span  = (end_date - start_date).days

    # Weight sampling by population so big metros get more donations
    pop = LOCATIONS_DF["population"].clip(lower=1).values
    weights = pop / pop.sum()

    n_unique_donors = int(n * 0.62)
    donor_pool = [102000000 + i * 31 for i in range(n_unique_donors)]

    records = []
    for i in range(n):
        idx = np.random.choice(len(LOCATIONS_DF), p=weights)
        row = LOCATIONS_DF.iloc[idx]

        zip_code   = str(row["zip"]).zfill(5)
        city       = row["city"]
        state_full = row["state_name"]
        county     = row["county_name"]

        if random.random() < 0.38:
            cid = random.choice(donor_pool)
        else:
            cid = 102000000 + (n_unique_donors + i) * 31

        raw = np.random.lognormal(mean=5.5, sigma=1.1)
        gift_amount = round(min(max(25.0, raw), 75000.0), 2)

        days_offset = random.randint(0, date_span)
        gift_date   = start_date + timedelta(days=days_offset)

        chapter, region = CHAPTER_MAP_REAL.get(state_full, ("National", "National"))

        records.append({
            "Constituent ID": cid,
            "Zip Code":       zip_code,
            "State":          state_full,
            "Gift Amount":    gift_amount,
            "Gift Date":      gift_date.strftime("%Y-%m-%d"),
            "city":           city,
            "county":         county,
            "Chapters":       chapter,
            "Regions":        region,
        })

    return pd.DataFrame(records)


def make_allocation_by_zip():
    """
    Pre-computed gap scores for every location.
    """
    records = []
    for _, row in LOCATIONS_DF.iterrows():
        zip_code   = str(row["zip"]).zfill(5)
        state      = row["state_id"] if "state_id" in row else row["state_name"][:2]
        county     = row["county_name"]
        state_full = row["state_name"]

        wealth     = round(random.uniform(18, 96), 2)
        households = max(100, int(row["population"] / 2.5)) if row["population"] > 0 else random.randint(500, 8000)

        donations_per_1k = round(random.uniform(0, 190), 2)
        predicted_per_1k = round(wealth * 1.75 + random.gauss(0, 18), 2)
        predicted_per_1k = max(0.0, predicted_per_1k)

        gap_score       = round(predicted_per_1k - donations_per_1k, 2)
        total_donations = round(donations_per_1k * households / 1000 * random.uniform(0.85, 1.15), 2)
        wealth_rank     = round(wealth + random.gauss(0, 4), 2)
        donation_rank   = round(donations_per_1k / 1.75 + random.gauss(0, 4), 2)

        if gap_score > 0 and wealth > 62 and donations_per_1k > 45:
            alloc = "short_term"
        elif gap_score > 0 and wealth > 52:
            alloc = "long_term"
        elif gap_score <= 0:
            alloc = "overperforming"
        else:
            alloc = "low_priority"

        # Use 2-letter state_id for state_code column
        state_code = row.get("state_id", state_full[:2]) if hasattr(row, "get") else row["state_id"]

        records.append({
            "zip":                 zip_code,
            "state_code":          state_code,
            "county_name":         county,
            "allocation_type":     alloc,
            "gap_score":           gap_score,
            "households":          households,
            "wealth_pca_0_100":    wealth,
            "wealth_rank":         wealth_rank,
            "donations_per_1k_hh": donations_per_1k,
            "donation_rank":       donation_rank,
            "total_donations":     total_donations,
        })

    return pd.DataFrame(records)


def make_events_table(n=58):
    event_locs = [
        ("New York",      "New York",       "10001"),
        ("Los Angeles",   "California",     "90001"),
        ("Chicago",       "Illinois",       "60601"),
        ("Houston",       "Texas",          "77001"),
        ("Miami",         "Florida",        "33101"),
        ("Atlanta",       "Georgia",        "30301"),
        ("Boston",        "Massachusetts",  "02101"),
        ("Seattle",       "Washington",     "98101"),
        ("Denver",        "Colorado",       "80202"),
        ("Nashville",     "Tennessee",      "37201"),
        ("Philadelphia",  "Pennsylvania",   "19101"),
        ("Phoenix",       "Arizona",        "85001"),
        ("Minneapolis",   "Minnesota",      "55401"),
        ("San Francisco", "California",     "94102"),
        ("Dallas",        "Texas",          "75201"),
        ("Charlotte",     "North Carolina", "28201"),
        ("Columbus",      "Ohio",           "43201"),
        ("San Diego",     "California",     "92101"),
        ("Austin",        "Texas",          "78701"),
        ("Portland",      "Oregon",         "97201"),
        ("Washington",    "District of Columbia", "20001"),
        ("Baltimore",     "Maryland",       "21201"),
        ("Detroit",       "Michigan",       "48226"),
        ("Tampa",         "Florida",        "33602"),
        ("Pittsburgh",    "Pennsylvania",   "15201"),
    ]

    start_date = datetime(2022, 4, 1)
    end_date   = datetime(2025, 10, 31)
    date_span  = (end_date - start_date).days

    used_names = set()
    records = []
    for i in range(n):
        city, state, zip_code = random.choice(event_locs)
        event_date = start_date + timedelta(days=random.randint(0, date_span))
        base_name = f"Moving Day {city} {event_date.year}"
        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name} ({suffix})"
            suffix += 1
        used_names.add(name)

        records.append({
            "Event":        name,
            "Event Date":   event_date.strftime("%Y-%m-%d"),
            "City":         city,
            "State":        state,
            "Zip Code":     zip_code,
            " $ Raised ":   round(random.uniform(9500, 135000), 2),
            "Participants": random.randint(55, 950),
            "Teams":        random.randint(6, 75),
        })

    return pd.DataFrame(records)


def make_all_zipcodes_table():
    return LOCATIONS_DF[["zip", "city", "state_id", "county_name"]].copy().rename(
        columns={"state_id": "state_id"}
    )


def make_chapters_regions_table():
    return pd.read_csv(os.path.join(_HERE, "state_chapter_region.csv"))


def make_wealth_table():
    records = []
    for _, row in LOCATIONS_DF.iterrows():
        zip_code = str(row["zip"]).zfill(5)
        pop      = row["population"] if row["population"] > 0 else 5000
        med_inc  = random.randint(35000, 280000)
        records.append({
            "GEO_ID":                      f"ZCTA5 {zip_code}",
            "NAME":                        f"ZCTA5 {zip_code}",
            "median_household_income":     med_inc,
            "per_capita_income":           int(med_inc * random.uniform(0.45, 0.75)),
            "poverty_rate":                round(random.uniform(2.0, 24.0), 1),
            "median_home_value":           random.randint(80000, 2800000),
            "homeownership_rate":          round(random.uniform(28.0, 82.0), 1),
            "college_degree_rate":         round(random.uniform(22.0, 82.0), 1),
            "unemployment_rate":           round(random.uniform(2.0, 11.0), 1),
            "gini_coefficient":            round(random.uniform(0.30, 0.62), 3),
            "mean_household_income":       int(med_inc * random.uniform(1.1, 1.9)),
            "income_25k_below_pct":        round(random.uniform(4.0, 28.0), 1),
            "income_25k_50k_pct":          round(random.uniform(9.0, 24.0), 1),
            "income_50k_75k_pct":          round(random.uniform(9.0, 20.0), 1),
            "income_75k_100k_pct":         round(random.uniform(7.0, 17.0), 1),
            "income_100k_150k_pct":        round(random.uniform(8.0, 20.0), 1),
            "income_150k_200k_pct":        round(random.uniform(3.0, 13.0), 1),
            "income_200k_plus_pct":        round(random.uniform(2.0, 28.0), 1),
            "bachelors_degree_pct":        round(random.uniform(14.0, 78.0), 1),
            "graduate_degree_pct":         round(random.uniform(5.0, 48.0), 1),
            "high_school_grad_pct":        round(random.uniform(48.0, 96.0), 1),
            "some_college_pct":            round(random.uniform(14.0, 36.0), 1),
            "housing_units_total":         max(50, int(pop / 2.5)),
            "occupied_units":              max(40, int(pop / 2.8)),
            "vacant_units":                random.randint(10, 2000),
            "owner_occupied_pct":          round(random.uniform(22.0, 82.0), 1),
            "renter_occupied_pct":         round(random.uniform(18.0, 78.0), 1),
            "median_gross_rent":           random.randint(600, 4800),
            "median_monthly_housing_cost": random.randint(500, 5200),
            "poverty_under_18_pct":        round(random.uniform(3.0, 36.0), 1),
            "poverty_65_plus_pct":         round(random.uniform(2.0, 20.0), 1),
            "employed_pct":                round(random.uniform(54.0, 76.0), 1),
            "labor_force_pct":             round(random.uniform(58.0, 80.0), 1),
            "median_age":                  round(random.uniform(26.0, 56.0), 1),
        })
    return pd.DataFrame(records)


def main():
    print(f"\nCreating demo SQLite database: {DB_PATH}")
    engine = create_engine(f"sqlite:///{DB_PATH}")

    print("  donation_table …", end=" ", flush=True)
    don_df = make_donation_table(4000)
    don_df.to_sql("donation_table",   engine, if_exists="replace", index=False)
    don_df.head(100).to_sql("donations_backup", engine, if_exists="replace", index=False)
    print(f"{len(don_df)} rows, {don_df['State'].nunique()} states")

    print("  allocation_by_zip …", end=" ", flush=True)
    alloc_df = make_allocation_by_zip()
    alloc_df.to_sql("allocation_by_zip", engine, if_exists="replace", index=False)
    print(f"{len(alloc_df)} rows")

    print("  events_table …", end=" ", flush=True)
    eve_df = make_events_table(58)
    eve_df.to_sql("events_table",  engine, if_exists="replace", index=False)
    eve_df.head(35).to_sql("events_backup", engine, if_exists="replace", index=False)
    print(f"{len(eve_df)} rows")

    print("  all_zipcodes_table …", end=" ", flush=True)
    zips_df = make_all_zipcodes_table()
    zips_df.to_sql("all_zipcodes_table", engine, if_exists="replace", index=False)
    print(f"{len(zips_df)} rows")

    print("  chapters_regions_table …", end=" ", flush=True)
    chap_df = make_chapters_regions_table()
    chap_df.to_sql("chapters_regions_table", engine, if_exists="replace", index=False)
    print(f"{len(chap_df)} rows")

    print("  wealth_table …", end=" ", flush=True)
    wea_df = make_wealth_table()
    wea_df.to_sql("wealth_table",  engine, if_exists="replace", index=False)
    wea_df.to_sql("wealth_backup", engine, if_exists="replace", index=False)
    print(f"{len(wea_df)} rows")

    print("\nDemo database ready!")
    print("  Next step: python -m streamlit run app.py")


if __name__ == "__main__":
    main()

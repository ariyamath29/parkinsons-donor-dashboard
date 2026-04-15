import pandas as pd
import re

def classify_location(zip_code):
    if pd.isna(zip_code):
        return None
    
    zip_str = str(zip_code).strip()
    
    if re.fullmatch(r"\d{5}", zip_str):
        return "US"
    
    return None

# creates csv with valid data for 50 U.S. States + District of Columbia
def us_mainland_data_only(donation, geo_data, mapping_df):
    donation_data = pd.read_csv(donation)

    donation_data["Gift Amount"] = (
        donation_data["Gift Amount"]
        .replace(r'[\$, ]', '', regex=True)
        .astype(float)
    )

    donation_data["Country"] = donation_data["Zip Code"].apply(classify_location)
    donation_data = donation_data.dropna(subset=["Country"])
    donation_data = donation_data[~donation_data["State"].isin(["AE", "AP", "Victoria", "Prince Edward Island", "Virgin Islands", "Puerto Rico"])]


    us_only = donation_data[donation_data["Country"] == "US"].copy()
    us_only = us_only.drop(columns=["Country"])

    us_only["Zip Code"] = us_only["Zip Code"].astype(str).str.zfill(5)
    geo_data["zip"] = geo_data["zip"].astype(str).str.zfill(5)
    geo_data = geo_data.rename(columns={"county_name": "county"})
    us_only = us_only.merge(
        geo_data[["zip", "city", "county"]],
        left_on="Zip Code",
        right_on="zip",
        how="left"
    )

    us_only = us_only.drop(columns=["zip"])
    
    us_only = us_only.merge(mapping_df, on="State", how="left")
    map_data = us_only.dropna(subset=["city", "county", "State"])
    return map_data

#creates csv with valid data for US mainland + territories
def us_with_territories(donation, geo):
    donation_data = pd.read_csv(donation)

    donation_data["Gift Amount"] = (
        donation_data["Gift Amount"]
        .replace(r'[\$, ]', '', regex=True)
        .astype(float)
    )
    donation_data["Country"] = donation_data["Zip Code"].apply(classify_location)
    donation_data = donation_data.dropna(subset=["Country"])
    donation_data = donation_data[~donation_data["State"].isin(["AE", "AP", "Victoria", "Prince Edward Island"])]


    us_only = donation_data[donation_data["Country"] == "US"].copy()
    us_only = us_only.drop(columns=["Country"])

    geo_data = pd.read_csv(geo)
    us_only["Zip Code"] = us_only["Zip Code"].astype(str).str.zfill(5)
    geo_data["zip"] = geo_data["zip"].astype(str).str.zfill(5)
    geo_data = geo_data.rename(columns={"county_name": "county"})

    us_only = us_only.merge(
        geo_data[["zip", "city", "county"]],
        left_on="Zip Code",
        right_on="zip",
        how="left"
    )

    us_only = us_only.drop(columns=["zip"])

    us_only = us_only.rename(columns={"city": "City", "county": "County"})
    map_data = us_only.dropna(subset=["City", "County"])
    return map_data

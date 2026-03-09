#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 23 18:32:10 2026

@author: emersonfrost
"""

#File that creates and stores zipcode mapping functions --> to city, to county, to state
#also contains callable functions to return subsets of the data that can be used for
#displaying data in folium map

#imports
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import geopandas as gpd 
import folium
import streamlit as st

#NOTE - local file paths because the files are too big to add to github
#import zip data frame and combine with county + state file
zip_file = gpd.read_file('/Users/emersonfrost/Desktop/bkind/spring_2026/data/zipcode_data/tl_2025_us_zcta520.shp')
zip_file = zip_file.to_crs(epsg=4326) 
zip_file = zip_file.rename(columns={"ZCTA5CE20": "zip"})
#county file
county_file = gpd.read_file('/Users/emersonfrost/Desktop/bkind/spring_2026/data/county_data/tl_2025_us_county.shp')
county_file = county_file.to_crs(zip_file.crs)
#combine
zip_with_county = gpd.sjoin(zip_file, county_file, how="left", predicate="intersects")
state_lookup = {
    "01": "Alabama",
    "02": "Alaska",
    "04": "Arizona",
    "05": "Arkansas",
    "06": "California",
    "08": "Colorado",
    "09": "Connecticut",
    "10": "Delaware",
    "11": "District of Columbia",
    "12": "Florida",
    "13": "Georgia",
    "15": "Hawaii",
    "16": "Idaho",
    "17": "Illinois",
    "18": "Indiana",
    "19": "Iowa",
    "20": "Kansas",
    "21": "Kentucky",
    "22": "Louisiana",
    "23": "Maine",
    "24": "Maryland",
    "25": "Massachusetts",
    "26": "Michigan",
    "27": "Minnesota",
    "28": "Mississippi",
    "29": "Missouri",
    "30": "Montana",
    "31": "Nebraska",
    "32": "Nevada",
    "33": "New Hampshire",
    "34": "New Jersey",
    "35": "New Mexico",
    "36": "New York",
    "37": "North Carolina",
    "38": "North Dakota",
    "39": "Ohio",
    "40": "Oklahoma",
    "41": "Oregon",
    "42": "Pennsylvania",
    "44": "Rhode Island",
    "45": "South Carolina",
    "46": "South Dakota",
    "47": "Tennessee",
    "48": "Texas",
    "49": "Utah",
    "50": "Vermont",
    "51": "Virginia",
    "53": "Washington",
    "54": "West Virginia",
    "55": "Wisconsin",
    "56": "Wyoming",
    "60": "American Samoa",
    "66": "Guam",
    "69": "Northern Mariana Islands",
    "72": "Puerto Rico",
    "78": "U.S. Virgin Islands"
}
zip_with_county["STATEFP"] = zip_with_county["STATEFP"].astype(str).str.zfill(2)
zip_with_county["state_name"] = zip_with_county["STATEFP"].map(state_lookup)
zip_with_county = zip_with_county.rename(columns = {'NAME':'county_name'})
zip_with_county['geometry'] = zip_with_county['geometry'].simplify(tolerance = 0.01)

#import city dataframe - save for later
city_df = pd.read_csv('/Users/emersonfrost/Desktop/bkind/spring_2026/data/uscities.csv')
city_df['zip_list'] = city_df.zips.str.strip().str.split(" ")

#create a new column w/ display
city_df['city_display'] = (
        city_df["city"] + ", " + 
        city_df["county_name"] + " County, " +
        city_df["state_name"] + " (City)"
    )
city_df['county_display'] = (
        city_df["county_name"] + " County, " +
        city_df["state_name"] + " (County)"
    )
city_df['state_display'] = (city_df['state_name'] + " (State)")

#get state names for county df 
county_file["STATEFP"] = county_file["STATEFP"].astype(str).str.zfill(2)
county_file['state_name'] = county_file["STATEFP"].map(state_lookup)
county_file = county_file.rename(columns = {'NAME':'county_name'})
county_file["geometry"] = county_file["geometry"].simplify(tolerance=0.01)

@st.cache_data
def getzipdf():
    return zip_with_county

@st.cache_data
def getcitydf():
    return city_df

@st.cache_data
def getcountydf():
    return county_file

#filter 1 - zipcodes from county

#filter 2 - zipcodes from county

#filter 3 - zipcodes from state...probably too much data (return counties)

#filter 4 - zipcodes by region...probably too much again (return states or counties)

def displaymap(region, lat, lng, zoom):
    m = folium.Map(
        location = [lat, lng], #is centered on the city given
        zoom_start = zoom,
        tiles = "cartodbpositron"
    )
    
    folium.GeoJson(
        region, #just the specified region
        name = 'ZIP Codes',
        style_function = lambda x: {
            'fillColor':'transparent',
            'color':'black',
            'weight':0.5 
        },
        tooltip = folium.GeoJsonTooltip(
            fields = ['zip'],
            aliases = ['ZIP Code: '] #can add more hover features later
            )
        ).add_to(m)
    
    #return the map 
    return m




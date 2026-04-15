#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 13:24:13 2026

@author: emersonfrost
"""

#pipeline which takes raw csv tables from census website & converts to single wealth table for upload

#imports
import pandas as pd
import numpy as np
import re


#education data cleaning
def get_edu_df(fn):
    #returned clean education dataframe
    edu_df = pd.read_csv(fn)
    
    #reduce to necessary columns / rename
    edu_df = edu_df[['GEO_ID', 'NAME', 'S1501_C01_016E', 'S1501_C01_017E', 'S1501_C01_018E',
                 'S1501_C01_019E', 'S1501_C01_020E', 'S1501_C01_021E', 'S1501_C01_022E',
                 'S1501_C01_023E', 'S1501_C01_024E', 'S1501_C01_025E', 'S1501_C01_026E',
                 'S1501_C01_027E']]
    edu_df = edu_df.iloc[1:]
    edu_df = edu_df.rename(columns = {'S1501_C01_016E':'pop_25_to_34',
                                      'S1501_C01_017E':'hs_25_to_34', 
                                      'S1501_C01_018E':'bd_25_to_34',
                                      'S1501_C01_019E':'pop_35_to_44', 
                                      'S1501_C01_020E':'hs_35_to_44', 
                                      'S1501_C01_021E':'bd_35_to_44', 
                                      'S1501_C01_022E':'pop_45_to_64',
                                      'S1501_C01_023E':'hs_45_to_64', 
                                      'S1501_C01_024E':'bd_45_to_64', 
                                      'S1501_C01_025E':'pop_65_plus',
                                      'S1501_C01_026E':'hs_65_plus',
                                      'S1501_C01_027E':'bd_65_plus'})
    
    cols = ['pop_25_to_34', 'hs_25_to_34', 'bd_25_to_34', 'pop_35_to_44',
        'hs_35_to_44', 'bd_35_to_44', 'pop_45_to_64', 'hs_45_to_64', 'bd_45_to_64',	'pop_65_plus', 'hs_65_plus', 'bd_65_plus']

    edu_df[cols] = (
        edu_df[cols]
        .replace(['-', '**', '***', 'N'], np.nan)
        .replace({',':'', '\+':'', '-':''}, regex=True)
        .astype(float)
        )

    #reset index so that it calls nearby
    edu_df = edu_df.sort_values("GEO_ID").reset_index(drop=True)
    #fill in empty data w/ the median (best we can do here)
    edu_df[cols] = edu_df[cols].fillna(edu_df[cols].median())
    
    #now we have a cleaned dataframe, replace population with percentages
    sel_cols = ['hs_25_to_34', 'bd_25_to_34','hs_35_to_44', 'bd_35_to_44','hs_45_to_64', 'bd_45_to_64', 'hs_65_plus', 'bd_65_plus']
    for i in sel_cols:
        m = re.search(r'\w{3}(\w+)', i)
        year = m[1]
        pops = edu_df[f"pop_{year}"].copy()
        med = pops.median()
        for j in range(len(pops)):
             if pops[j] == 0:
                 pops[j] = med
        edu_df[i] = edu_df[i] / pops
      

    #replace any zeros for percentages (for education & poverty) with national average (are no zero education rates / workers)
    edu_df = edu_df.replace(0, np.nan)
    edu_df.iloc[:,2:] = edu_df.iloc[:,2:].fillna(edu_df.iloc[:,2:].median())
    return edu_df


#Poverty + employment data cleaning
def get_pov_df(fn):
    pov_df = pd.read_csv(fn)
    
    #reduce to necessary columns + renaming
    pov_df = pov_df[['GEO_ID', 'NAME', 'S1701_C01_001E', 'S1701_C01_038E', 'S1701_C01_039E', 'S1701_C02_035E', 'S1701_C02_036E']]
    pov_df = pov_df.iloc[1:]
    pov_df = pov_df.rename(columns = {'S1701_C01_001E':'pop',
                                      'S1701_C01_038E':'pov_below_50',
                                      'S1701_C01_039E':'pov_below_125',
                                      'S1701_C02_035E':'worked_ft', 
                                      'S1701_C02_036E':'worked_pt'})
    
    #cleaning / filling in nans
    cols = ['pop', 'pov_below_50', 'pov_below_125', 'worked_ft', 'worked_pt']

    pov_df[cols] = (
        pov_df[cols]
        .replace(['-', '**', '***', 'N'], np.nan)
        .replace({',':'', '\+':'', '-':''}, regex=True)
        .astype(float)
        )

    pov_df[cols] = pov_df[cols].fillna(pov_df[cols].median())
    
    #normalize (percentage for each)
    sel_cols = ['pov_below_50', 'pov_below_125', 'worked_ft', 'worked_pt']

    pops = pov_df['pop'].replace(0.0, pov_df['pop'].median())

    pov_df[sel_cols] = pov_df[sel_cols].div(pops, axis=0)
    pov_df = pov_df.drop(columns = ['pop'])
    cols = ['worked_ft', 'worked_pt']
    pov_df[cols] = pov_df[cols].replace(0, np.nan)
    pov_df[cols] = pov_df[cols].fillna(pov_df[cols].median())
    
    return pov_df


def get_housing_df(fn):
    hp_df = pd.read_csv(fn)
    
    #cleaning + column reduction
    #S2503_C01_024E - median monthly cost for housing
    
    #TODO - SEE IF I SHOULD ADD MORE COLUMNS (percentage of income)
    
    hp_df = hp_df.iloc[1:]
    hp_df = hp_df[['GEO_ID', 'NAME', 'S2503_C01_024E']]
    print(hp_df.shape)
    hp_df = hp_df.rename(columns = {'S2503_C01_024E':'median_hp_per_month'})
    
    cols = ['median_hp_per_month']
    hp_df[cols] = (
        hp_df[cols]
        .replace(['-', '**', '***', 'N'], np.nan)
        .replace({',':'', '\+':'', '-':''}, regex=True)
        .astype(float)
        )

    #replace empty with national median
    hp_df[cols] = hp_df[cols].fillna(hp_df[cols].median())
    
    #return
    return hp_df

#now income data
def get_income_df(fn):
    #read file
    inc_df = pd.read_csv(fn)
    df = inc_df[['GEO_ID', 'NAME', 'S1901_C01_001E', 'S1901_C01_002E', 'S1901_C01_003E', 'S1901_C01_004E', 'S1901_C01_005E', 'S1901_C01_006E', 
                     'S1901_C01_007E', 'S1901_C01_008E', 'S1901_C01_009E', 'S1901_C01_010E', 'S1901_C01_011E', 'S1901_C01_012E', 'S1901_C01_012M',
                     'S1901_C01_013E', 'S1901_C01_013M']]
    
    #rename + drop first row
    df = df.rename(columns = {'S1901_C01_001E':'num_households',
                              'S1901_C01_002E': 'lt_10_000',
                              'S1901_C01_003E': '10_000_to_15_000',
                              'S1901_C01_004E': '15_000_to_25_000',
                              'S1901_C01_005E': '25_000_to_35_000',
                              'S1901_C01_006E': '35_000_to_50_000',
                              'S1901_C01_007E': '50_000_to_75_000',
                              'S1901_C01_008E': '75_000_to_100_000',
                              'S1901_C01_009E': '100_000_to_150_000',
                              'S1901_C01_010E': '150_000_to_200_000',
                              'S1901_C01_011E': 'gt_200_000',
                              'S1901_C01_012E': 'median_income',
                              'S1901_C01_012M': 'median_income_error',
                              'S1901_C01_013E': 'mean_income',
                              'S1901_C01_013M': 'mean_income_error'})
    df = df.iloc[1:]
    
    #clean to remove nans
    cols = ['num_households', 'lt_10_000', '10_000_to_15_000','15_000_to_25_000',	'25_000_to_35_000', '35_000_to_50_000', '50_000_to_75_000',	
            '75_000_to_100_000', '100_000_to_150_000', '150_000_to_200_000', 'gt_200_000', 'median_income',
            'median_income_error', 'mean_income', 'mean_income_error']
    
    df[cols] = (
        df[cols]
        .replace(['-', '**', '***', 'N'], np.nan)
        .replace({',':'', '\+':'', '-':''}, regex=True)
        .astype(float)
        )
    
    #replace nans with median
    df[cols] = df[cols].fillna(df[cols].median())
    
    #do the same for num_households, median_income, mean_income (replace 0s)
    cols = ['num_households', 'median_income', 'mean_income']
    df[cols] = df[cols].replace(0, np.nan)
    df[cols] = df[cols].fillna(df[cols].median())
    
    return df
    

    
    
        
    d
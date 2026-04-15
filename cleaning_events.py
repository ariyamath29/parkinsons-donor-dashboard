#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 11:13:58 2026

@author: emersonfrost
"""

#cleaning script for csv with moving day events

#imports
import pandas as pd
import numpy as np

def clean_events_df(fn):
    
    #open file
    df = pd.read_csv(fn)
    
    print(df.columns)
    #format
    df = df.drop(columns = ['Internal Event Name'])
    #event date to datetime
    df['Event Date'] = pd.to_datetime(df['Event Date']) 
    #$Raised to a double precision
    df[" $ Raised "] = (
        df[" $ Raised "]
        .replace(r'[\$, ]', '', regex=True)
        .replace(r'-', '', regex = True)
        .str.strip()
        .replace('', 0)
        .astype(float)
    )
    #dropping comma from end of City
    df['City'] = df['City'].replace(',', '')
    
    #remove row if nan event name
    df = df.dropna()
    
    #to string again for zipcode column
    df["Zip Code"] = df["Zip Code"].astype(int)
    df["Zip Code"] = df["Zip Code"].astype(str).str.zfill(5)
    
    #NOTE --> should check that cities / zipcodes are in the all_zips table...
    #TODO
    
    #return cleaned 
    return df

'''
#check in main clause whether it cleans correctly before populating Neon
fn = '/Users/emersonfrost/Desktop/bkind/spring_2026/data/past_moving_days.csv'

clean_df = clean_events_df(fn)
clean_df.head(5)
#string
print(type(clean_df['Zip Code'].iloc[0]))
'''
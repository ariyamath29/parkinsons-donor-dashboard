#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 11:08:46 2026

@author: emersonfrost
"""

#functions for neon (update table... access... etc.)

#imports
from sqlalchemy import create_engine
from sqlalchemy import text
import pandas as pd
import numpy as np
from update_wealth_data import get_edu_df, get_pov_df, get_housing_df, get_income_df

#connection string
connection_string = "postgresql://neondb_owner:npg_Z7JzTAO2xCGR@ep-polished-firefly-am4k7m5f.c-5.us-east-1.aws.neon.tech/neondb?sslmode=require"

#engine setup
_engine = None
def getengine():
    global _engine
    if _engine is None:
        _engine = create_engine(connection_string)
    return _engine


#TABLE GETTER
#old version --> need to check functionality down the line 
def get_table(engine, name):
    df = pd.read_sql(f"SELECT * FROM {name}", engine)
    return df

#maybe need to use this?
'''
def get_table(engine, name):
    with engine.connect() as conn:
        return pd.read_sql(f"SELECT * FROM {name}", conn)
'''

#updating current donation data with
def update_donation_table(engine, name, new_df):
    #adding a new csv to the data warehouse
    
    #existing
    df = pd.read_sql(f"SELECT * FROM {name}", engine)
    
    #check shape
    is_valid = True
    if ((new_df.shape[1] == df.shape[1]) and (not new_df.isna().any().any())):
        comb = pd.concat([new_df, df], axis = 0)
    else:
        is_valid = False
    
    #then update neon
    if is_valid:
        comb.to_sql("donation_table", engine, if_exists = 'replace', index = False)
    #return whether or not it updated
    return is_valid

#updating wealth table
def update_wealth_table(edu_df, pov_df, hp_df, inc_df, engine):
    #combining the 4 dataframes to 1 (using merge)
    comb = pd.merge(inc_df, edu_df, on = ['GEO_ID', 'NAME'], how = 'left')
    comb2 = pd.merge(comb, pov_df, on = ['GEO_ID', 'NAME'], how = 'left')
    merged_df = pd.merge(comb2, hp_df, on = ['GEO_ID', 'NAME'], how = 'left')
    
    #correct number of columns and no nans
    is_valid = (merged_df.shape[1] == 34) and (not merged_df.isna().any().any())
    if is_valid:
        #update neon table
        merged_df.to_sql("wealth_table", engine, if_exists = 'replace', index = False)
    
    #return a boolean
    return is_valid
    
#updating moving day events table
def update_event_table(engine, name, new_df):
    #existing 
    df = pd.read_sql(f"SELECT * FROM {name}", engine)
    
    #check shape
    is_valid = True
    if ((new_df.shape[1] == df.shape[1]) and (not new_df.isna().any().any())):
        comb = pd.concat([new_df, df], axis = 0)
    else:
        is_valid = False
        
    #updating neon
    if is_valid:
        comb.to_sql("events_table", engine, if_exists = 'replace', index = False)
        
    return is_valid

#TODO

#save as a backup
def backup_donation_table(engine, name):
    
    #makes the backup table the same as the current version
    existing_donations = pd.read_sql(f"SELECT * FROM {name}", engine)
    existing_donations.to_sql("donations_backup", engine, if_exists = "replace", index = False)
    
    #returns a subset of the table --> called and displayed by st.dataframe
    table_subset = existing_donations.iloc[:25]
    return table_subset
    
def backup_events_table(engine, name):
    
    #get existing table
    existing_events = pd.read_sql(f"SELECT * FROM {name}", engine)
    existing_events.to_sql("events_backup", engine, if_exists = "replace", index = False)
    
    #return a subset to display in UI
    table_subset = existing_events.iloc[:25]
    return table_subset 

def backup_wealth_table(engine, name):
    
    #get existing neon table
    existing_wealth = pd.read_sql(f"SELECT * FROM {name}", engine)
    existing_wealth.to_sql("wealth_backup", engine, if_exists = "replace", index = False)
    
    #return a subset
    table_subset = existing_wealth.iloc[:25]
    return table_subset

def backup_all(engine):
    #calls all three functions above... 
    name1 = "donation_table"
    name2 = "events_table"
    name3 = "wealth_table"
    
    don_sub = backup_donation_table(engine, name1)
    eve_sub = backup_events_table(engine, name2)
    wea_sub = backup_wealth_table(engine, name3)
    
    #return three subsets --> display all of them in UI
    return don_sub, eve_sub, wea_sub

def reset_wealth_table(engine, backup_name):
    #get existing backup table
    old_wealth = pd.read_sql(f"SELECT * FROM {backup_name}", engine)
    old_wealth.to_sql("wealth_table", engine, if_exists = "replace", index = False)
    
    #return a subset
    table_subset = old_wealth.iloc[:25]
    return table_subset

def reset_events_table(engine, backup_name):
    #get existing backup table for events
    old_events = pd.read_sql(f"SELECT * FROM {backup_name}", engine)
    old_events.to_sql("events_table", engine, if_exists = "replace", index = False)
    
    #table subset to return for ui
    table_subset = old_events.iloc[:25]
    return table_subset

def reset_donation_table(engine, backup_name):
    #get existing backup table for events
    old_donations = pd.read_sql(f"SELECT * FROM {backup_name}", engine)
    old_donations.to_sql("donation_table", engine, if_exists = "replace", index = False)
    
    #table subset to return for ui
    table_subset = old_donations.iloc[:25]
    return table_subset


def donation_backup_diff(engine):
    curr_length = pd.read_sql('SELECT COUNT(donation_table."State") FROM donation_table', engine).iloc[0,0]
    back_length = pd.read_sql('SELECT COUNT(donations_backup."State") FROM donations_backup', engine).iloc[0,0]
    return back_length - curr_length

def events_backup_diff(engine):
    curr_length = pd.read_sql('SELECT COUNT(events_table."Event") FROM events_table', engine).iloc[0,0]
    back_length = pd.read_sql('SELECT COUNT(events_backup."Event") FROM events_backup', engine).iloc[0,0]
    return back_length - curr_length

def prep_df_for_analysis_tab(engine):
    #df = calls the df
    #new_df = df[['city', 'state', ....]]
    pass
'''
#Testing update feature
edu_df = get_edu_df('/Users/emersonfrost/Desktop/bkind/spring_2026/data/edu_attainment/edu_att.csv')
pov_df = get_pov_df('/Users/emersonfrost/Desktop/bkind/spring_2026/data/poverty_data/pov_and_emp_data.csv')
hp_df = get_housing_df('/Users/emersonfrost/Desktop/bkind/spring_2026/data/house_price_data/housing_data.csv')
inc_df = get_income_df('/Users/emersonfrost/Desktop/bkind/spring_2026/data/wealth_data/national_wealth_data.csv')


engine = getengine()


og_df = pd.read_csv('/Users/emersonfrost/Desktop/bkind/spring_2026/src/correct_wealth_table.csv')
print(og_df.shape)
print(og_df.head(5))

#now the one pulled from neon
update_wealth_table(edu_df, pov_df, hp_df, inc_df, engine)
wealth_table = "wealth_table"
df = pd.read_sql(f"SELECT * FROM {wealth_table} LIMIT 5", engine)
print(df.shape)
'''





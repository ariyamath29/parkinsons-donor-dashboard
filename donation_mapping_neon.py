#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr  5 16:21:29 2026

@author: emersonfrost
"""

#creating two new tables in Neon that map zipcodes to chapter, region, city, etc..

#imports for neon
from sqlalchemy import create_engine
from sqlalchemy import text
import pandas as pd


#connection string — local SQLite demo database
import os as _os
_DB_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "demo_data.db")
connection_string = f"sqlite:///{_DB_PATH}"

#engine connect
engine = create_engine(connection_string)

'''
#creating dataframe for zipcodes mapped to locations
zip_df = pd.read_csv('/Users/emersonfrost/Desktop/bkind/uszips.csv')
zip_df["zip"] = zip_df["zip"].astype(str).str.zfill(5)


zip_df.to_sql("all_zipcodes_table", engine, if_exists = 'replace', index = False)

#check connection
z = "all_zipcodes_table"
existing_wealth_df = pd.read_sql(f"SELECT * FROM {z} LIMIT 5", engine)
print(existing_wealth_df)
'''

#now creating dataframe for chapters + regions
_csv_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'state_chapter_region.csv')
chap_df = pd.read_csv(_csv_path)
chap_df.to_sql("chapters_regions_table", engine, if_exists = 'replace', index = False)

'''
#check connection
c = "chapters_regions_table"
cr_table = pd.read_sql(f"SELECT * FROM {c} LIMIT 5", engine)
print(cr_table)
'''


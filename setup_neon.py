#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 10:50:13 2026

@author: emersonfrost
"""

#populating neon data table with donation data

#imports for neon
from sqlalchemy import create_engine
from sqlalchemy import text
import pandas as pd


#connection string
connection_string = "postgresql://neondb_owner:npg_Z7JzTAO2xCGR@ep-polished-firefly-am4k7m5f.c-5.us-east-1.aws.neon.tech/neondb?sslmode=require"

#engine connect
engine = create_engine(connection_string)

# test
with engine.connect() as conn:
    result = conn.execute(text("SELECT NOW()"))
    print(result.fetchall())


#importing dataframe & adding it to external database
don_df = pd.read_csv('/Users/emersonfrost/Desktop/bkind/spring_2026/src/valid_donation_us.csv')

#fixing zipcode issue (too short)
don_df['Zip Code'] = don_df['Zip Code'].astype(str)
print(len(don_df.iloc[4,1]))
for i in range(len(don_df['Zip Code'])):
    if len(don_df.iloc[i, 1]) == 4:
        don_df.iloc[i, 1] = '0' + don_df.iloc[i, 1]
        
#adding to the external warehouse
don_df.to_sql("donation_table", engine, if_exists = "replace", index = False)

#check connection
donation_table = "donation_table"
existing_don_df = pd.read_sql(f"SELECT * FROM {donation_table} LIMIT 5", engine)
print(existing_don_df)




#NOTE... If you want to reset the table --> run this whole script
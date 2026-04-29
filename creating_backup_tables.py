#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 16:53:26 2026

@author: emersonfrost
"""

#creating base level backup tables for neon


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


#donation table backup
donation_table = "donation_table"
existing_donations = pd.read_sql(f"SELECT * FROM {donation_table}", engine)
existing_donations.to_sql("donations_backup", engine, if_exists = "replace", index = False)

#events table backup
event_table = "events_table"
existing_events = pd.read_sql(f"SELECT * FROM {event_table}", engine)
existing_events.to_sql("events_backup", engine, if_exists = "replace", index = False)

#wealth table backup
wealth_table = "wealth_table"
existing_wealth_df = pd.read_sql(f"SELECT * FROM {wealth_table}", engine)
existing_wealth_df.to_sql("wealth_backup", engine, if_exists = "replace", index = False)
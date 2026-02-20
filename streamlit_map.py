#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 11:31:24 2026

@author: emersonfrost
"""

#Streamlit app for map display w/ two tabs 

import streamlit as st


st.title("Parkinson's Foundation Interactive Donor Map")

# Create tabs
tab_a, tab_b = st.tabs(["Interactive Map", "Data Analysis"])

#Map - w/ PyDeck
with tab_a:
    st.header("Interactive Map")
    

#Data Analysis - smaller map w/ folium
with tab_b:
    st.header("Data Analysis")
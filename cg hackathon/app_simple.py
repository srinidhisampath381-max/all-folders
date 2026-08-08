"""
Simple Streamlit app - debug version
"""
import streamlit as st
import pandas as pd
from pathlib import Path
import numpy as np

st.set_page_config(page_title="Capacity Forecasting", layout="wide")

st.title("📊 Capacity Forecasting Dashboard")

# Load data
st.write("Loading data...")
data_path = Path("cleaned_data.csv")

if not data_path.exists():
    st.error("❌ cleaned_data.csv not found!")
    st.stop()

try:
    df = pd.read_csv(data_path)
    st.success(f"✅ Loaded {len(df):,} records with {len(df.columns)} columns")
    
    # Display basic info
    st.header("📋 Data Preview")
    st.write(f"Shape: {df.shape}")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Basic statistics
    st.header("📊 Statistics")
    st.write(df.describe())
    
except Exception as e:
    st.error(f"Error loading data: {e}")
    import traceback
    st.write(traceback.format_exc())

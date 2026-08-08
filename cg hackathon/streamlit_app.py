import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Capacity Forecasting", layout="wide")
st.title("📊 Capacity Forecasting Dashboard")

data_path = Path("cleaned_data.csv")
if not data_path.exists():
    st.error("❌ cleaned_data.csv not found!")
    st.stop()

df = pd.read_csv(data_path)
st.success(f"✅ Loaded {len(df):,} records")

with st.sidebar:
    st.header("Controls")
    selected_host = st.selectbox("Select Host", sorted(df["hostname"].unique()))

filtered = df[df["hostname"] == selected_host].copy()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Host", selected_host)
col2.metric("Records", f"{len(filtered):,}")
col3.metric("Date Range", f"{filtered['date'].min()[:10]} to {filtered['date'].max()[:10]}")
col4.metric("Columns", len(filtered.columns))

st.subheader("Data Preview")
st.dataframe(filtered.head(20), use_container_width=True)

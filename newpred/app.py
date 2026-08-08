from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

CPU, MEM = "cpu total pct", "mem util"
CPU_LIMIT, MEM_LIMIT = 80, 85
ROOT = Path(__file__).parent
DROP_META = [
    "tzoffset", "cto ait number", "cto primary ait", "cto primary ait name",
    "cto os type", "cto os name", "cto model", "cto ait name",
    "cto serial number", "cto primary ip", "cto build complete",
]
DROP_MODEL = ["date", "day_name", "future_cpu_pct", "future_memory_pct", "cpu_overuse_risk", "memory_overuse_risk"]
st.set_page_config(page_title="AI Capacity Forecasting", page_icon=":chart_with_upwards_trend:", layout="wide")


def find_dataset():
    names = ["cleaned_data.csv", "sample_capacity_forecasting_dataset.csv", "processed_capacity_data.csv"]
    return next((ROOT / n for n in names if (ROOT / n).exists()), next(iter(sorted(ROOT.glob("*.csv"))), None))


def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    if not {"hostname", "date"}.issubset(df.columns):
        st.error("Dataset must contain hostname and date columns.")
        st.stop()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["hostname", "date"]).drop_duplicates()
    df = df.drop(columns=[c for c in DROP_META if c in df.columns])
    for col in df.columns.difference(["hostname", "date"]):
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().any():
            df[col] = converted
    nums, cats = df.select_dtypes(np.number).columns, df.select_dtypes(["object", "category"]).columns
    df[nums] = df[nums].replace([np.inf, -np.inf], np.nan).fillna(df[nums].median())
    df[cats] = df[cats].fillna("unknown")
    return df.drop(columns=[c for c in df.columns if df[c].nunique(dropna=True) <= 1]).sort_values(["hostname", "date"]).reset_index(drop=True)


def add_features(df):
    df = df.copy()
    df["hour"], df["day_of_week"], df["month"] = df["date"].dt.hour, df["date"].dt.dayofweek, df["date"].dt.month
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_business_hour"] = df["hour"].between(9, 18).astype(int)
    lag_cols = [CPU, MEM, "net bytes in rate", "net bytes out rate", "disk reads rate", "disk writes rate", "disk rw rate", "ctx switch rate"]
    for col in [c for c in lag_cols if c in df.columns]:
        g = df.groupby("hostname")[col]
        df[f"{col}_lag_1"], df[f"{col}_lag_3"] = g.shift(1), g.shift(3)
        df[f"{col}_rolling_mean_3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        df[f"{col}_rolling_max_6"] = g.transform(lambda s: s.shift(1).rolling(6, min_periods=1).max())
    df["future_cpu_pct"] = df.groupby("hostname")[CPU].shift(-1)
    df["future_memory_pct"] = df.groupby("hostname")[MEM].shift(-1)
    df["cpu_overuse_risk"] = (df["future_cpu_pct"] >= CPU_LIMIT).astype(int)
    df["memory_overuse_risk"] = (df["future_memory_pct"] >= MEM_LIMIT).astype(int)
    return df.dropna().reset_index(drop=True)


def model_frame(df, target, columns=None):
    x = df.drop(columns=[c for c in DROP_MODEL + [target] if c in df.columns])
    x = pd.get_dummies(x, drop_first=False)
    return (x.reindex(columns=columns, fill_value=0) if columns else x), df[target]


def latest_input(df, columns):
    latest = df.sort_values("date").tail(1).drop(columns=[c for c in DROP_MODEL if c in df.columns])
    return pd.get_dummies(latest, drop_first=False).reindex(columns=columns, fill_value=0)


@st.cache_data
def load_data(uploaded=None):
    source = uploaded or find_dataset()
    if source is None:
        st.error("No CSV dataset found. Place your CSV beside app.py or upload one from the sidebar.")
        st.stop()
    df = clean_data(pd.read_csv(source))
    missing = [c for c in [CPU, MEM] if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()
    return add_features(df)


def split_fit(model, x, y):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)
    return model.fit(x_train, y_train), x_test, y_test


@st.cache_resource
def train_models(df):
    cpu_x, cpu_y = model_frame(df, "future_cpu_pct")
    cols = cpu_x.columns.tolist()
    mem_x, mem_y = model_frame(df, "future_memory_pct", cols)
    reg = dict(n_estimators=100, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf = dict(n_estimators=100, max_depth=16, class_weight="balanced", random_state=42, n_jobs=-1)
    cpu_model, cpu_tx, cpu_ty = split_fit(RandomForestRegressor(**reg), cpu_x, cpu_y)
    mem_model, mem_tx, mem_ty = split_fit(RandomForestRegressor(**reg), mem_x, mem_y)
    cpu_rx, cpu_ry = model_frame(df, "cpu_overuse_risk", cols)
    mem_rx, mem_ry = model_frame(df, "memory_overuse_risk", cols)
    cpu_risk, cpu_rtx, cpu_rty = split_fit(RandomForestClassifier(**clf), cpu_rx, cpu_ry)
    mem_risk, mem_rtx, mem_rty = split_fit(RandomForestClassifier(**clf), mem_rx, mem_ry)
    cpu_pred, mem_pred = cpu_model.predict(cpu_tx), mem_model.predict(mem_tx)
    metrics = {
        "cpu_mae": mean_absolute_error(cpu_ty, cpu_pred),
        "cpu_rmse": np.sqrt(mean_squared_error(cpu_ty, cpu_pred)),
        "cpu_r2": r2_score(cpu_ty, cpu_pred),
        "memory_mae": mean_absolute_error(mem_ty, mem_pred),
        "memory_rmse": np.sqrt(mean_squared_error(mem_ty, mem_pred)),
        "memory_r2": r2_score(mem_ty, mem_pred),
        "cpu_risk_accuracy": accuracy_score(cpu_rty, cpu_risk.predict(cpu_rtx)),
        "memory_risk_accuracy": accuracy_score(mem_rty, mem_risk.predict(mem_rtx)),
    }
    return {"cpu": cpu_model, "memory": mem_model, "cpu_risk": cpu_risk, "memory_risk": mem_risk, "features": cols, "metrics": metrics}


def status(value, limit):
    return "High Risk" if value >= limit else "Watch" if value >= limit - 15 else "Healthy"


def recommendation(cpu, mem, host):
    if cpu >= CPU_LIMIT and mem >= MEM_LIMIT:
        return f"{host} may face CPU and memory pressure. Increase capacity or shift workload."
    if cpu >= CPU_LIMIT:
        return f"{host} may become CPU constrained. Add CPU cores or move jobs away from peak hours."
    if mem >= MEM_LIMIT:
        return f"{host} may face memory pressure. Review memory-heavy services or increase memory."
    return f"{host} looks stable for the next forecast step. Continue monitoring peak patterns."


def limit_line(df, y, limit, title):
    fig = px.line(df, x="date", y=y, title=title)
    fig.add_hline(y=limit, line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)


def overview(df):
    left, right = st.columns(2)
    with left:
        limit_line(df, CPU, CPU_LIMIT, "CPU Utilization Trend")
    with right:
        limit_line(df, MEM, MEM_LIMIT, "Memory Utilization Trend")
    hourly = df.groupby("hour", as_index=False)[[CPU, MEM]].mean()
    daily = df.groupby("day_name", as_index=False)[CPU].mean()
    daily["day_name"] = pd.Categorical(daily["day_name"], ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], ordered=True)
    left, right = st.columns(2)
    left.plotly_chart(px.line(hourly, x="hour", y=[CPU, MEM], markers=True, title="Average Usage by Hour"), use_container_width=True)
    right.plotly_chart(px.bar(daily.sort_values("day_name"), x="day_name", y=CPU, title="Average CPU by Weekday"), use_container_width=True)


def prediction(df, models, host):
    x = latest_input(df, models["features"])
    pred_cpu, pred_mem = float(models["cpu"].predict(x)[0]), float(models["memory"].predict(x)[0])
    risk_cpu, risk_mem = int(models["cpu_risk"].predict(x)[0]), int(models["memory_risk"].predict(x)[0])
    values = [("Predicted CPU", f"{pred_cpu:.1f}%", status(pred_cpu, CPU_LIMIT)), ("Predicted Memory", f"{pred_mem:.1f}%", status(pred_mem, MEM_LIMIT)), ("CPU Overuse Risk", "High" if risk_cpu else "Normal"), ("Memory Overuse Risk", "High" if risk_mem else "Normal")]
    for col, args in zip(st.columns(4), values):
        col.metric(*args)
    msg = recommendation(pred_cpu, pred_mem, host)
    (st.error if pred_cpu >= CPU_LIMIT or pred_mem >= MEM_LIMIT else st.warning if pred_cpu >= CPU_LIMIT - 15 or pred_mem >= MEM_LIMIT - 15 else st.success)(msg)
    st.info(f"{host} historically peaks on {df.groupby('day_name')[CPU].mean().idxmax()} around {int(df.groupby('hour')[CPU].mean().idxmax())}:00.")


def eda(df, all_df, location_col):
    charts = [(px.histogram, CPU, "CPU Distribution"), (px.histogram, MEM, "Memory Distribution"), (px.box, CPU, "CPU Outlier Detection"), (px.box, MEM, "Memory Outlier Detection")]
    for i in range(0, len(charts), 2):
        left, right = st.columns(2)
        for col, (chart, metric, title) in zip([left, right], charts[i:i + 2]):
            col.plotly_chart(chart(df, x=metric if chart == px.histogram else None, y=metric if chart == px.box else None, title=title), use_container_width=True)
    numeric = df.select_dtypes(np.number)
    corr_cols = [c for c in numeric.columns if numeric[c].nunique() > 1][:20]
    if len(corr_cols) > 2:
        st.plotly_chart(px.imshow(numeric[corr_cols].corr(), title="Correlation Heatmap", color_continuous_scale="RdBu_r"), use_container_width=True)
    if location_col:
        summary = all_df.groupby(location_col, as_index=False)[[CPU, MEM]].mean()
        st.plotly_chart(px.bar(summary, x=location_col, y=[CPU, MEM], barmode="group", title="Location-wise Capacity Load"), use_container_width=True)


def anomalies(df):
    metric = st.selectbox("Metric", [c for c in [CPU, MEM, "net bytes in rate", "net bytes out rate", "disk rw rate"] if c in df.columns])
    data = df.assign(anomaly=df[metric] > df[metric].mean() + 3 * df[metric].std())
    st.plotly_chart(px.scatter(data, x="date", y=metric, color="anomaly", title=f"{metric} Anomaly Detection"), use_container_width=True)
    spikes = data[data["anomaly"]]
    st.metric("Detected Spikes", f"{len(spikes):,}")
    st.dataframe(spikes[["hostname", "date", metric, CPU, MEM]].tail(100), use_container_width=True)


def plan(df):
    summary = df.groupby("hostname").agg(avg_cpu=(CPU, "mean"), peak_cpu=(CPU, "max"), avg_memory=(MEM, "mean"), peak_memory=(MEM, "max"), cpu_risk_events=("cpu_overuse_risk", "sum"), memory_risk_events=("memory_overuse_risk", "sum")).reset_index()
    summary["priority_score"] = summary["peak_cpu"] * .35 + summary["peak_memory"] * .35 + summary["cpu_risk_events"] * .15 + summary["memory_risk_events"] * .15
    summary = summary.sort_values("priority_score", ascending=False)
    fig = go.Figure([go.Bar(x=summary["hostname"], y=summary["peak_cpu"], name="Peak CPU"), go.Bar(x=summary["hostname"], y=summary["peak_memory"], name="Peak Memory")])
    fig.update_layout(title="Host Priority Comparison", barmode="group")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(summary, use_container_width=True)


st.title("AI Driven Capacity Forecasting & Optimization")
st.caption("Predict CPU, memory, bottlenecks, spikes, and capacity risk from historical server usage.")
with st.sidebar:
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
df = load_data(uploaded_file)
with st.spinner("Training forecasting models for this dataset..."):
    models = train_models(df)
with st.sidebar:
    st.header("Controls")
    selected_host = st.selectbox("Hostname", sorted(df["hostname"].dropna().unique()))
    location_col = "cto location" if "cto location" in df.columns else None
    selected_location = st.selectbox("Location", ["All"] + sorted(df[location_col].dropna().unique())) if location_col else "All"
    page = st.radio("Dashboard", ["Executive Overview", "AI Prediction", "EDA Insights", "Anomaly Detection", "Optimization Plan", "Model Performance"])
filtered = df[df["hostname"] == selected_host].copy()
if selected_location != "All" and location_col:
    filtered = filtered[filtered[location_col] == selected_location]
if filtered.empty:
    st.warning("No records available for the selected filters.")
    st.stop()
latest = filtered.sort_values("date").tail(1)
top_metrics = [("Selected Host", selected_host), ("Current CPU", f"{float(latest[CPU].iloc[0]):.1f}%"), ("Current Memory", f"{float(latest[MEM].iloc[0]):.1f}%"), ("Records", f"{len(filtered):,}"), ("Location", selected_location)]
for col, args in zip(st.columns(5), top_metrics):
    col.metric(*args)

if page == "Executive Overview":
    overview(filtered)
elif page == "AI Prediction":
    st.subheader("Next-Step Forecast")
    prediction(filtered, models, selected_host)
elif page == "EDA Insights":
    st.subheader("Exploratory Data Analysis")
    eda(filtered, df, location_col)
elif page == "Anomaly Detection":
    st.subheader("Spike, Bottleneck, and Anomaly Detection")
    anomalies(filtered)
elif page == "Optimization Plan":
    st.subheader("Capacity Optimization Plan")
    plan(df)
else:
    st.subheader("Model Performance")
    m = models["metrics"]
    values = [("CPU MAE", f"{m['cpu_mae']:.2f}"), ("CPU R2", f"{m['cpu_r2']:.2f}"), ("Memory MAE", f"{m['memory_mae']:.2f}"), ("Memory R2", f"{m['memory_r2']:.2f}"), ("CPU Risk Accuracy", f"{m['cpu_risk_accuracy']:.2f}"), ("Memory Risk Accuracy", f"{m['memory_risk_accuracy']:.2f}")]
    for col, args in zip(st.columns(6), values):
        col.metric(*args)

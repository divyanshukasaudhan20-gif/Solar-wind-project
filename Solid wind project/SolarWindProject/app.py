import os
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PRED_PATH = os.path.join(RESULTS_DIR, "anomaly_predictions.csv")
CATALOG_PATH = os.path.join(RESULTS_DIR, "final_anomalous_intervals.csv")

st.set_page_config(page_title="Solar Wind Anomaly Explorer", layout="wide")
st.title("Solar Wind Anomaly Detection & Space Weather Explorer (2014–2024)")


@st.cache_data
def load_data():
    df = pd.read_csv(PRED_PATH, index_col="timestamp", parse_dates=True)
    cat = pd.read_csv(CATALOG_PATH, parse_dates=["start_time", "end_time"])
    return df, cat


if not (os.path.exists(PRED_PATH) and os.path.exists(CATALOG_PATH)):
    st.error("Missing processed files in results/. Run clean_data.py, detect_anomalies.py, and physics_and_dst.py first.")
    st.stop()

df, cat = load_data()

st.sidebar.header("Filter Controls")
year = st.sidebar.selectbox("Select Year", list(range(2014, 2025)), index=1)
method = st.sidebar.radio("Highlight Method", ["Both (Stat & ML)", "Isolation Forest (ML)", "Modified Z-Score (Stat)"])
only_geoeffective = st.sidebar.checkbox("Show Only Geoeffective Intervals (Dst <= -50 nT)", value=False)

sub = df[df.index.year == year]
sub_cat = cat[cat["start_time"].dt.year == year]
if only_geoeffective:
    sub_cat = sub_cat[sub_cat["geoeffective"]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Detected Intervals", len(sub_cat))
c2.metric("Geoeffective Storms", int(sub_cat["geoeffective"].sum()))
c3.metric("Peak Solar Wind Speed", f"{sub['Vsw'].max():.0f} km/s")
c4.metric("Strongest Geomagnetic Storm", f"{sub['Dst'].min():.0f} nT")

fig = make_subplots(
    rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
    subplot_titles=("Solar Wind Speed Vsw (km/s)", "Proton Density Np (cm^-3)",
                    "IMF Magnitude |B| & Bz (nT)", "Geomagnetic Dst Index (nT)")
)

fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Vsw", line=dict(color="#1f77b4")), row=1, col=1)
fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Np", line=dict(color="#2ca02c")), row=2, col=1)
fig.add_trace(go.Scatter(x=sub.index, y=sub["B_mag"], name="|B|", line=dict(color="#111111")), row=3, col=1)
fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz_gsm"], name="Bz GSM", line=dict(color="#d62728", width=1)), row=3, col=1)
fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst", line=dict(color="#9467bd")), row=4, col=1)

if method in ["Both (Stat & ML)", "Isolation Forest (ML)"]:
    ml_pts = sub[sub["ml_anomaly"] == 1]
    fig.add_trace(go.Scatter(
        x=ml_pts.index, y=ml_pts["Vsw"], mode="markers",
        name="ML Anomaly (IF)", marker=dict(color="orange", size=5)
    ), row=1, col=1)

if method in ["Both (Stat & ML)", "Modified Z-Score (Stat)"]:
    st_pts = sub[sub["stat_anomaly"] == 1]
    fig.add_trace(go.Scatter(
        x=st_pts.index, y=st_pts["B_mag"], mode="markers",
        name="Stat Anomaly (Z-Score)", marker=dict(color="dodgerblue", size=5)
    ), row=3, col=1)

for _, row in sub_cat.iterrows():
    fig.add_vrect(
        x0=row["start_time"], x1=row["end_time"],
        fillcolor="red" if row["geoeffective"] else "gray",
        opacity=0.15, line_width=0
    )

fig.update_layout(height=850, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

st.subheader(f"Detected Anomalous Intervals Catalogue ({year})")
st.dataframe(sub_cat, use_container_width=True)
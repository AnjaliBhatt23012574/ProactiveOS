# streamlit_app.py
"""
Streamlit dashboard for ProactiveOS

Run: streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime
import plotly.graph_objs as go

from utils import get_db_conn, load_model, safe_kill, safe_suspend, safe_resume, safe_set_nice, DB_PATH, MODEL_DIR

st.set_page_config(layout="wide", page_title="ProactiveOS Dashboard")

# Load models if available
iso = load_model("isolation_forest.joblib")
predictor = load_model("predictor_rf.joblib")

DRY_RUN = True  # default to safe mode; toggled in UI

@st.cache_data(ttl=5)
def load_latest_system(n=200):
    conn = get_db_conn()
    q = f"SELECT * FROM system_metrics ORDER BY ts DESC LIMIT {n}"
    df = pd.read_sql_query(q, conn)
    if df.empty:
        return df
    df['dt'] = pd.to_datetime(df['ts'], unit='s')
    df = df.sort_values('ts')
    return df

@st.cache_data(ttl=5)
def load_top_processes(limit=15):
    conn = get_db_conn()
    q = f"""
    SELECT pm.ts, pm.pid, pm.name, pm.cpu_percent, pm.mem_percent, pm.io_read_bytes, pm.io_write_bytes
    FROM process_metrics pm
    JOIN (SELECT DISTINCT ts FROM process_metrics ORDER BY ts DESC LIMIT 1) t ON pm.ts = t.ts
    ORDER BY pm.cpu_percent DESC
    LIMIT {limit}
    """
    df = pd.read_sql_query(q, conn)
    return df

def compute_anomaly_scores(df):
    if iso is None:
        return None
    X = df[['cpu_percent','mem_percent']].values
    scores = iso.decision_function(X)  # higher = more normal
    # map to simple severity
    # low score => anomaly
    out = pd.Series(scores, index=df.index)
    return out

def predict_next(df):
    if predictor is None:
        return None
    # build lag features consistent with training: lags 1..6
    recent = df.set_index(pd.to_datetime(df['ts'], unit='s')).sort_index()
    feat = recent[['cpu_percent','mem_percent']].copy()
    for lag in [1,2,3,4,5,6]:
        feat[f'cpu_lag_{lag}'] = feat['cpu_percent'].shift(lag)
        feat[f'mem_lag_{lag}'] = feat['mem_percent'].shift(lag)
    feat = feat.dropna()
    if feat.empty:
        return None
    last = feat.iloc[-1:].drop(columns=['cpu_percent','mem_percent']).values
    pred = predictor.predict(last)
    # predictor returns array with two outputs (cpu_next, mem_next)
    cpu_pred, mem_pred = float(pred[0][0]) if isinstance(pred[0], (list,tuple,np.ndarray)) else float(pred[0]), float(pred[0][1]) if isinstance(pred[0], (list,tuple,np.ndarray)) else None
    # robustly handle scikit-learn shapes: if multioutput, pred shape (1,2)
    if hasattr(pred, "shape") and pred.shape[1]==2:
        cpu_pred = float(pred[0,0])
        mem_pred = float(pred[0,1])
    return {"cpu_next": cpu_pred, "mem_next": mem_pred}

def show_timeseries(df):
    st.subheader("System Resource Timeline")
    if df.empty:
        st.write("No data yet. Run monitor.py to collect metrics.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['dt'], y=df['cpu_percent'], name='CPU %'))
    fig.add_trace(go.Scatter(x=df['dt'], y=df['mem_percent'], name='Memory %'))
    st.plotly_chart(fig, use_container_width=True)

def show_top_processes(df):
    st.subheader("Top Processes (Latest Sample)")
    st.dataframe(df[['pid','name','cpu_percent','mem_percent','io_read_bytes','io_write_bytes']])

def show_anomalies(df):
    st.subheader("Anomalies (detected by IsolationForest)")
    if iso is None:
        st.info("No anomaly model present. Train with train_model.py")
        return
    scores = compute_anomaly_scores(df)
    df2 = df.copy()
    df2['score'] = scores
    # Lower score indicates anomaly
    thr = st.slider("Anomaly score threshold (lower = more anomalous)", min_value=float(df2['score'].min()), max_value=float(df2['score'].max()), value=float(df2['score'].quantile(0.05)))
    anomalies = df2[df2['score'] <= thr]
    st.write(f"Found {len(anomalies)} anomalous system samples (threshold = {thr:.4f})")
    st.dataframe(anomalies[['dt','cpu_percent','mem_percent','score']].sort_values('dt', ascending=False).head(50))

def remediation_controls(proc_df):
    st.subheader("Remediation (Careful!)")
    global DRY_RUN
    DRY_RUN = st.checkbox("Dry run mode (no destructive actions)", value=True)

    # Filter out invalid PIDs (<= 0) to avoid Streamlit errors
    proc_df = proc_df[proc_df['pid'] >= 1]

    cols = st.columns([2, 1, 1, 1, 1])

    with cols[0]:
        pid = st.number_input(
            "PID",
            min_value=1,
            value=int(proc_df['pid'].iloc[0]) if not proc_df.empty else 1
        )
        name = st.text_input(
            "Process name",
            value=proc_df['name'].iloc[0] if not proc_df.empty else ""
        )

    with cols[1]:
        if st.button("Suspend"):
            res = safe_suspend(pid, dry_run=DRY_RUN)
            st.write(res)

    with cols[2]:
        if st.button("Resume"):
            res = safe_resume(pid, dry_run=DRY_RUN)
            st.write(res)

    with cols[3]:
        nice_val = st.slider(
            "nice value (-20 to 19)",
            min_value=-20,
            max_value=19,
            value=10
        )
        if st.button("Set nice"):
            res = safe_set_nice(pid, nice_val, dry_run=DRY_RUN)
            st.write(res)

    with cols[4]:
        if st.button("Kill"):
            st.warning("Killing a process is destructive. Confirm.")
            res = safe_kill(pid, dry_run=DRY_RUN)
            st.write(res)


def main():
    st.title("ProactiveOS — Resource Management & Anomaly Detection")
    st.write("Prototype dashboard — monitor + anomaly detection + prediction + remediation.")
    left, right = st.columns([3,1])

    with right:
        st.write("## Controls")
        if st.button("Reload Models"):
            st.experimental_rerun()
        st.write(f"Models directory: `{MODEL_DIR}`")
        st.write("Tip: Run `python train_model.py` after collecting historical data with `monitor.py`.")

    with left:
        df = load_latest_system(500)
        show_timeseries(df)
        st.write("---")
        show_anomalies(df)
        st.write("---")
        preds = predict_next(df)
        if preds:
            st.metric("Predicted CPU % (next)", f"{preds['cpu_next']:.2f}")
            st.metric("Predicted MEM % (next)", f"{preds['mem_next']:.2f}")
        else:
            st.info("Predictor not available or insufficient data.")

    # Right side: top processes + remediation
    st.write("---")
    proc_df = load_top_processes()
    show_top_processes(proc_df)
    remediation_controls(proc_df)

if __name__ == "__main__":
    main()

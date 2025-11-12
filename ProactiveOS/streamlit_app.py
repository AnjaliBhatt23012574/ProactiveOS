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
    out = pd.Series(scores, index=df.index)
    return out

def predict_next(df):
    if predictor is None:
        return None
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
    cpu_pred, mem_pred = None, None
    if hasattr(pred, "shape") and len(pred.shape) == 2 and pred.shape[1] == 2:
        cpu_pred = float(pred[0,0])
        mem_pred = float(pred[0,1])
    else:
        # fallback for single-output
        cpu_pred = float(pred[0])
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
    thr = st.slider("Anomaly score threshold (lower = more anomalous)",
                    min_value=float(df2['score'].min()),
                    max_value=float(df2['score'].max()),
                    value=float(df2['score'].quantile(0.05)))
    anomalies = df2[df2['score'] <= thr]
    st.write(f"Found {len(anomalies)} anomalous system samples (threshold = {thr:.4f})")
    st.dataframe(anomalies[['dt','cpu_percent','mem_percent','score']].sort_values('dt', ascending=False).head(50))

# ✅ Fixed and Improved Remediation Section
import psutil
import streamlit as st

def remediation_controls(proc_df):
    st.header("Remediation (Careful!)")

    dry_run = st.checkbox("Dry run mode (no destructive actions)", value=True)

    pid_to_name = dict(zip(proc_df["pid"], proc_df["name"]))
    name_to_pid = dict(zip(proc_df["name"], proc_df["pid"]))

    # Initialize session state
    if "selected_pid" not in st.session_state:
        st.session_state.selected_pid = list(pid_to_name.keys())[0] if len(pid_to_name) else None
    if "selected_name" not in st.session_state:
        st.session_state.selected_name = pid_to_name.get(st.session_state.selected_pid, None)

    # --- Handle PID selection ---
    try:
        selected_pid = st.number_input(
            "PID",
            min_value=0,
            value=int(st.session_state.selected_pid) if st.session_state.selected_pid else 0,
            step=1,
            key="pid_input",
        )
    except Exception:
        selected_pid = 0

    # Auto-sync name when PID changes
    if selected_pid in pid_to_name:
        st.session_state.selected_pid = selected_pid
        st.session_state.selected_name = pid_to_name[selected_pid]
    else:
        # If PID no longer exists, reset to first available
        if pid_to_name:
            st.session_state.selected_pid = list(pid_to_name.keys())[0]
            st.session_state.selected_name = pid_to_name[st.session_state.selected_pid]
        else:
            st.session_state.selected_pid = None
            st.session_state.selected_name = None

    # --- Handle Name selection ---
    try:
        selected_name = st.selectbox(
            "Process Name",
            options=list(name_to_pid.keys()),
            index=list(name_to_pid.keys()).index(st.session_state.selected_name)
            if st.session_state.selected_name in name_to_pid
            else 0,
            key="name_select",
        )
    except Exception:
        selected_name = None

    # Auto-sync PID when Name changes
    if selected_name in name_to_pid:
        st.session_state.selected_name = selected_name
        st.session_state.selected_pid = name_to_pid[selected_name]
    else:
        # Reset gracefully if name is gone
        if name_to_pid:
            st.session_state.selected_name = list(name_to_pid.keys())[0]
            st.session_state.selected_pid = name_to_pid[st.session_state.selected_name]
        else:
            st.session_state.selected_name = None
            st.session_state.selected_pid = None

    st.write(f"**Selected PID:** {st.session_state.selected_pid}")
    st.write(f"**Selected Name:** {st.session_state.selected_name}")

    # --- Remediation actions ---
    from utils import safe_kill, safe_suspend, safe_resume, safe_set_nice

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("Suspend"):
            st.write(safe_suspend(st.session_state.selected_pid, dry_run))
    with col2:
        if st.button("Resume"):
            st.write(safe_resume(st.session_state.selected_pid, dry_run))
    with col3:
        nice_val = st.slider("nice value (-20 to 19)", -20, 19, 10)
        if st.button("Set nice"):
            st.write(safe_set_nice(st.session_state.selected_pid, nice_val, dry_run))
    with col4:
        if st.button("Kill"):
            st.write(safe_kill(st.session_state.selected_pid, dry_run))

def main():
    st.title("ProactiveOS — Resource Management & Anomaly Detection")
    st.write("Prototype dashboard — monitor + anomaly detection + prediction + remediation.")
    left, right = st.columns([3,1])

    with right:
        st.write("## Controls")
        if st.button("Reload Models"):
            st.rerun()  # ✅ fixed deprecated call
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
            if preds['mem_next'] is not None:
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

# train_model.py
"""
Train anomaly detector (IsolationForest) and a short-term prediction model (RandomForestRegressor).
This script reads the system_metrics table and builds models saved to models/.
"""
import os
import argparse
import pandas as pd
import numpy as np
from utils import get_db_conn, save_model, load_model
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def load_system_df(conn):
    df = pd.read_sql_query("SELECT * FROM system_metrics ORDER BY ts ASC", conn)
    if df.empty:
        raise RuntimeError("No data in system_metrics. Run monitor first to collect history.")
    # create time index
    df['dt'] = pd.to_datetime(df['ts'], unit='s')
    df.set_index('dt', inplace=True)
    return df

def build_features(df, lags=[1,2,3,4,5,6]):
    # Resample to 1s or keep as-sampled. Here assume roughly regular sampling.
    # We'll create lag features for cpu and mem
    feat = df[['cpu_percent','mem_percent']].copy()
    for lag in lags:
        feat[f'cpu_lag_{lag}'] = feat['cpu_percent'].shift(lag)
        feat[f'mem_lag_{lag}'] = feat['mem_percent'].shift(lag)
    feat = feat.dropna()
    return feat

def train_anomaly_detector(df):
    # Use recent data to train IsolationForest on system-level numeric features
    X = df[['cpu_percent','mem_percent']].values
    iso = IsolationForest(n_estimators=200, contamination='auto', random_state=42)
    iso.fit(X)
    return iso

def train_predictor(feat):
    # Predict next cpu_percent and mem_percent using lag features
    # Build X,y with target next step
    y_cpu = feat['cpu_percent'].shift(-1).dropna()
    y_mem = feat['mem_percent'].shift(-1).dropna()
    common_index = y_cpu.index.intersection(y_mem.index)
    X = feat.loc[common_index].drop(columns=['cpu_percent','mem_percent'])
    y = pd.DataFrame({
        'cpu_next': y_cpu.loc[common_index],
        'mem_next': y_mem.loc[common_index]
    })
    # We'll train two separate models or a single multi-output regressor
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    print("Predictor MSE:", mse)
    return rf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    conn = get_db_conn()
    df = load_system_df(conn)
    feat = build_features(df)
    print("Training anomaly detector...")
    iso = train_anomaly_detector(df)
    save_model(iso, "isolation_forest.joblib")
    print("Anomaly model saved.")

    print("Training predictor...")
    rf = train_predictor(feat)
    save_model(rf, "predictor_rf.joblib")
    print("Predictor saved.")

if __name__ == "__main__":
    main()

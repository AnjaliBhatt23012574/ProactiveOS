# ProactiveOS — Prototype

## Overview
ProactiveOS is a prototype OS-level intelligent resource manager and anomaly detector.

This repository includes:
- `monitor.py` — background agent that samples system and process metrics.
- `train_model.py` — trains an IsolationForest anomaly detector and RandomForest predictor.
- `streamlit_app.py` — Streamlit dashboard for visualization and remediation.
- `utils.py` — helper functions.
- `requirements.txt` — dependencies.

## Quick start (local prototype)

1. Create virtualenv & install:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

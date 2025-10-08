# utils.py
import os
import time
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import psutil
from sklearn.ensemble import IsolationForest, RandomForestRegressor

DB_PATH = os.getenv("PROACTIVE_DB", "proactiveos.db")
MODEL_DIR = os.getenv("PROACTIVE_MODELDIR", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def get_db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn

def init_db():
    conn = get_db_conn()
    cur = conn.cursor()
    # system_metrics stores sampled system-level metrics aggregated per sample
    cur.execute("""
    CREATE TABLE IF NOT EXISTS system_metrics (
        ts INTEGER PRIMARY KEY,
        cpu_percent REAL,
        mem_percent REAL,
        disk_io_read_bytes REAL,
        disk_io_write_bytes REAL,
        net_bytes_sent REAL,
        net_bytes_recv REAL
    )""")
    # process_metrics stores per-process snapshot (one row per pid per timestamp)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS process_metrics (
        ts INTEGER,
        pid INTEGER,
        name TEXT,
        cpu_percent REAL,
        mem_percent REAL,
        io_read_bytes REAL,
        io_write_bytes REAL,
        PRIMARY KEY (ts, pid)
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS anomalies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER,
        pid INTEGER,
        name TEXT,
        metric TEXT,
        score REAL,
        severity TEXT,
        details TEXT
    )""")
    conn.commit()
    return conn

def insert_system_metrics(conn, rec):
    # rec: dict with ts (int ms) and metrics
    df = pd.DataFrame([rec])
    df.to_sql("system_metrics", conn, if_exists="append", index=False)

def insert_process_metrics(conn, rows):
    # rows: list of dicts
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_sql("process_metrics", conn, if_exists="append", index=False)

def sample_system_metrics():
    ts = int(time.time())
    cpu = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    mem = vm.percent
    # disk io since boot; we store counters and the monitor will write deltas if needed.
    disk = psutil.disk_io_counters()
    net = psutil.net_io_counters()
    rec = {
        "ts": ts,
        "cpu_percent": cpu,
        "mem_percent": mem,
        "disk_io_read_bytes": disk.read_bytes,
        "disk_io_write_bytes": disk.write_bytes,
        "net_bytes_sent": net.bytes_sent,
        "net_bytes_recv": net.bytes_recv
    }
    return rec

def sample_top_n_processes(n=10, sort_by='cpu_percent'):
    procs = []
    for p in psutil.process_iter(attrs=["pid","name"]):
        try:
            info = p.info
            cpu = p.cpu_percent(interval=None)
            mem = p.memory_percent()
            io = p.io_counters() if p.is_running() else None
            read = io.read_bytes if io else 0
            write = io.write_bytes if io else 0
            procs.append({
                "pid": info["pid"],
                "name": info.get("name",""),
                "cpu_percent": cpu,
                "mem_percent": mem,
                "io_read_bytes": read,
                "io_write_bytes": write
            })
        except Exception:
            continue
    procs_sorted = sorted(procs, key=lambda x: x.get(sort_by,0), reverse=True)[:n]
    return procs_sorted

# Model IO helpers
def save_model(obj, name):
    path = os.path.join(MODEL_DIR, name)
    joblib.dump(obj, path)
    return path

def load_model(name):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        return None
    return joblib.load(path)

# Safety wrappers for actions
def safe_kill(pid, dry_run=True):
    """
    Attempt to terminate a process gracefully, then force kill.
    Returns dict(status, message)
    """
    if dry_run:
        return {"status":"dry_run","message":f"Would kill PID {pid}"}
    try:
        p = psutil.Process(pid)
        p.terminate()
        gone, alive = psutil.wait_procs([p], timeout=3)
        if alive:
            p.kill()
        return {"status":"ok","message":f"Killed PID {pid}"}
    except Exception as e:
        return {"status":"error","message":str(e)}

def safe_suspend(pid, dry_run=True):
    if dry_run:
        return {"status":"dry_run","message":f"Would suspend PID {pid}"}
    try:
        p = psutil.Process(pid)
        p.suspend()
        return {"status":"ok","message":f"Suspended PID {pid}"}
    except Exception as e:
        return {"status":"error","message":str(e)}

def safe_resume(pid, dry_run=True):
    if dry_run:
        return {"status":"dry_run","message":f"Would resume PID {pid}"}
    try:
        p = psutil.Process(pid)
        p.resume()
        return {"status":"ok","message":f"Resumed PID {pid}"}
    except Exception as e:
        return {"status":"error","message":str(e)}

def safe_set_nice(pid, nice, dry_run=True):
    if dry_run:
        return {"status":"dry_run","message":f"Would set nice {nice} on PID {pid}"}
    try:
        p = psutil.Process(pid)
        p.nice(nice)
        return {"status":"ok","message":f"Set nice {nice} on PID {pid}"}
    except Exception as e:
        return {"status":"error","message":str(e)}

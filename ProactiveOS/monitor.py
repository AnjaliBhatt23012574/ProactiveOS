# monitor.py
"""
Run this as a background agent (e.g. systemd service / screen / tmux)
It samples system and top-N processes and writes into SQLite for downstream model training and realtime use.
"""
import time
import argparse
from utils import init_db, insert_system_metrics, insert_process_metrics, sample_system_metrics, sample_top_n_processes, get_db_conn

def run_monitor(interval=5, top_n=15):
    conn = init_db()
    print("ProactiveOS monitor started. DB:", conn)
    # Initial call to cpu_percent for accurate next sampling
    import psutil
    psutil.cpu_percent(interval=None)
    while True:
        try:
            ts = int(time.time())
            sys_rec = sample_system_metrics()
            sys_rec["ts"] = ts
            insert_system_metrics(conn, sys_rec)

            procs = sample_top_n_processes(n=top_n, sort_by='cpu_percent')
            for p in procs:
                p["ts"] = ts
            insert_process_metrics(conn, procs)

            # simple console heartbeat
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Sampled system + {len(procs)} procs")
            time.sleep(interval)
        except KeyboardInterrupt:
            print("Monitor stopping")
            break
        except Exception as e:
            print("Monitor error:", e)
            time.sleep(interval)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProactiveOS Monitor")
    parser.add_argument("--interval", type=int, default=5, help="sampling interval seconds")
    parser.add_argument("--topn", type=int, default=15, help="top N processes to sample")
    args = parser.parse_args()
    run_monitor(interval=args.interval, top_n=args.topn)

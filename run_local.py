"""
Local Run Script — Launches all services without Docker

Starts: Ingestion (8000), Forecast (8001), Load Manager (8002), Dashboard (8501)
All using SQLite instead of PostgreSQL.
"""
import subprocess
import sys
import os
import time
import signal

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Set environment for local execution
env = os.environ.copy()
env.update({
    "DB_MODE": "sqlite",
    "SQLITE_PATH": os.path.join(PROJECT_ROOT, "data", "ev_charging.db"),
    "SIMULATOR_DATA_FILE": os.path.join(PROJECT_ROOT, "data", "synthetic", "charging_data.csv"),
    "SIMULATOR_SPEED": "0.1",  # Fast replay for demo
    "SIMULATOR_ENABLED": "true",
    "INGESTION_SERVICE_URL": "http://localhost:8000",
    "FORECAST_SERVICE_URL": "http://localhost:8001",
    "LOAD_MANAGER_SERVICE_URL": "http://localhost:8002",
    "MODELS_DIR": os.path.join(PROJECT_ROOT, "services", "forecast", "trained_models"),
    "PYTHONPATH": PROJECT_ROOT,
})

processes = []


def cleanup(sig=None, frame=None):
    print("\n\nShutting down all services...")
    for p in processes:
        try:
            p.terminate()
        except Exception:
            pass
    for p in processes:
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
    print("All services stopped.")
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def start_service(name, module, port, cwd):
    """Start a uvicorn service."""
    print(f"  Starting {name} on port {port}...")
    p = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", f"app.main:app",
         "--host", "0.0.0.0", "--port", str(port), "--reload"],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    processes.append(p)
    return p


def start_streamlit(cwd):
    """Start the Streamlit dashboard."""
    print(f"  Starting Dashboard on port 8501...")
    p = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/main.py",
         "--server.port=8501", "--server.address=0.0.0.0",
         "--server.headless=true"],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    processes.append(p)
    return p


def main():
    print("=" * 60)
    print("EV Charging Load Forecasting Platform — Local Launch")
    print("=" * 60)

    # Check data exists
    data_file = env["SIMULATOR_DATA_FILE"]
    if not os.path.exists(data_file):
        print(f"\nData file not found: {data_file}")
        print("Run: python scripts/generate_data.py")
        sys.exit(1)

    # Check models exist
    models_dir = env["MODELS_DIR"]
    if not os.path.exists(os.path.join(models_dir, "lstm_model.pt")):
        print(f"\nTrained models not found in: {models_dir}")
        print("Run: python scripts/train_models.py")
        sys.exit(1)

    # Remove old SQLite DB for fresh start
    db_path = env["SQLITE_PATH"]
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"Cleared old database: {db_path}")

    print("\nStarting services...")

    # 1. Ingestion service
    start_service("Ingestion", "app.main:app", 8000,
                  os.path.join(PROJECT_ROOT, "services", "ingestion"))
    time.sleep(2)

    # 2. Forecast service
    start_service("Forecast", "app.main:app", 8001,
                  os.path.join(PROJECT_ROOT, "services", "forecast"))
    time.sleep(2)

    # 3. Load Manager service
    start_service("Load Manager", "app.main:app", 8002,
                  os.path.join(PROJECT_ROOT, "services", "load_manager"))
    time.sleep(2)

    # 4. Dashboard
    start_streamlit(os.path.join(PROJECT_ROOT, "services", "dashboard"))

    print("\n" + "=" * 60)
    print("All services started!")
    print("=" * 60)
    print(f"\n  Ingestion API:  http://localhost:8000/docs")
    print(f"  Forecast API:   http://localhost:8001/docs")
    print(f"  Load Manager:   http://localhost:8002/docs")
    print(f"  Dashboard:      http://localhost:8501")
    print(f"\nPress Ctrl+C to stop all services.")
    print("=" * 60)

    # Keep running
    try:
        while True:
            # Check if any process died
            for i, p in enumerate(processes):
                if p.poll() is not None:
                    print(f"\n⚠ Service process {i} exited with code {p.returncode}")
            time.sleep(5)
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()

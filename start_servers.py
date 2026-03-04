import subprocess
import os

env = os.environ.copy()
env["PYTHONPATH"] = r"c:\Users\chara\OneDrive\Desktop\EV"
env["INGESTION_SERVICE_URL"] = "http://localhost:8000"
env["FORECAST_SERVICE_URL"] = "http://localhost:8001"
env["LOAD_MANAGER_SERVICE_URL"] = "http://localhost:8002"

procs = []

services = [
    ("ingestion", ["python", "-m", "uvicorn", "services.ingestion.app.main:app", "--port", "8000"]),
    ("forecast", ["python", "-m", "uvicorn", "services.forecast.app.main:app", "--port", "8001"]),
    ("load_manager", ["python", "-m", "uvicorn", "services.load_manager.app.main:app", "--port", "8002"]),
    ("dashboard", ["python", "-m", "streamlit", "run", "services/dashboard/app/main.py", "--server.port", "8501"])
]

for name, cmd in services:
    f_out = open(f"{name}_out.log", "w")
    f_err = open(f"{name}_err.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=f_out, stderr=f_err)
    procs.append(p)

print("Started all 4 services. Writing logs to *_out.log and *_err.log.")

try:
    for p in procs:
        p.wait()
except KeyboardInterrupt:
    for p in procs:
        p.terminate()

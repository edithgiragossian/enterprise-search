"""Reproducible preflight and foreground launch for a prepared local installation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import os
import socket
import subprocess
import sys
import tomllib

import frontend_client as api
from run_enterprise_app import ui_ready

ROOT = Path(__file__).resolve().parent
MODEL = Path("models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf")
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
CORE_PYTHON = Path(".venv/bin/python")
UI_PYTHON = Path("data/environment/streamlit_venv/bin/python")
RUNS = Path("data/evaluation/frontend_runs")
PORTS = (8000, 8501)


class DeploymentError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise DeploymentError(message)


def requirement_lines(value):
    return {line.strip() for line in value.splitlines() if line.strip() and not line.lstrip().startswith("#")}


def hash_model(path, expected=MODEL_SHA):
    require(path.is_file(), f"Missing local model: {MODEL}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        header = f.read(4)
        require(header == b"GGUF", "Local model does not have a GGUF header.")
        digest.update(header)
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    require(actual == expected, "Local GGUF checksum differs from the pinned model. No model was downloaded or changed.")
    return {"sha256": actual, "size_bytes": path.stat().st_size}


def validate_config(path):
    with path.open("rb") as f:
        conf = tomllib.load(f)
    server, browser = conf.get("server", {}), conf.get("browser", {})
    require(server.get("address") == "127.0.0.1" and type(server.get("port")) is int and server["port"] == 8501,
            "Streamlit configuration must bind to 127.0.0.1:8501.")
    require(server.get("headless") is True and server.get("fileWatcherType") == "none",
            "Unexpected Streamlit process settings.")
    require(browser.get("gatherUsageStats") is False, "Streamlit usage statistics must remain disabled.")
    require(server.get("enableCORS", True) is True and server.get("enableXsrfProtection", True) is True,
            "Streamlit CORS and XSRF protections must not be disabled.")
    require(browser.get("serverAddress") == "127.0.0.1", "Unexpected Streamlit browser address.")
    return {"frontend_host": "127.0.0.1", "frontend_port": 8501, "usage_stats": False}


def capture(python, args, root):
    p = subprocess.run([str(python), *args], cwd=root, text=True, capture_output=True)
    require(p.returncode == 0, f"Environment command failed: {args[0]} {args[1] if len(args) > 1 else ''}")
    return p.stdout


def environment_check(root, python_path, venv_path, lock_path):
    python = root / python_path
    require(python.is_file(), f"Missing Python environment: {python_path}. See README installation instructions.")
    lock = root / lock_path
    require(lock.is_file(), f"Missing dependency lock: {lock_path}")
    info = json.loads(capture(python, ["-c", "import json,platform,sys;print(json.dumps({'prefix':sys.prefix,'python':platform.python_version(),'system':platform.system(),'machine':platform.machine()}))"], root))
    require(Path(info["prefix"]).resolve() == (root / venv_path).resolve(),
            f"Python interpreter is not using the expected environment: {venv_path}")
    current = requirement_lines(capture(python, ["-m","pip","freeze"], root))
    pinned = requirement_lines(lock.read_text(encoding="utf-8"))
    require(bool(pinned) and current == pinned, f"Installed packages differ from {lock_path}; no dependencies changed.")
    capture(python, ["-m","pip","check"], root)
    return {"python":info["python"],"system":info["system"],"machine":info["machine"],"locked_packages":len(pinned)}


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def require_ports_free():
    for port in PORTS:
        require(not port_in_use(port), f"Port {port} is occupied. Stop the existing application before launching another.")


def doctor(root=ROOT):
    require(root.is_dir(), "Project folder unavailable.")
    for name in ("enterprise_api.py", "frontend_app.py", "frontend_client.py", "run_enterprise_app.py",
                 "rag_engine.py", "reranker.py", "local_llm.py", "citation_audit.py", "service_monitor.py"):
        require((root / name).is_file(), f"Missing project file: {name}")
    print("Checking pinned core environment...", flush=True)
    core = environment_check(root, CORE_PYTHON, Path(".venv"), Path("requirements.txt"))
    print("Checking pinned frontend environment...", flush=True)
    frontend = environment_check(root, UI_PYTHON, Path("data/environment/streamlit_venv"), Path("requirements-ui.txt"))
    require(core["python"] == frontend["python"] and core["machine"] == frontend["machine"],
            "The core and frontend interpreters differ.")
    require(core["python"].split(".")[:2] == ["3","12"], "The tested deployment requires Python 3.12.")
    tested_platform = core["system"] == "Darwin" and core["machine"] == "x86_64"
    if not tested_platform:
        print("Note: this deployment was tested on Intel macOS; this platform has not been validated.", flush=True)
    print("Checking local model checksum and vector storage...", flush=True)
    model = hash_model(root / MODEL)
    vector = root / "qdrant_storage"
    require(vector.is_dir() and any(vector.iterdir()),
            "Prepared vector index not found; follow README indexing and validation instructions.")
    config = validate_config(root / ".streamlit/config.toml")
    print("Core and frontend locks, local GGUF, vector storage and loopback configuration: PASSED", flush=True)
    print("The integrated live smoke test additionally verifies the retrieval and generation resources.", flush=True)
    return {"core":core,"frontend":frontend,"tested_intel_macos":tested_platform,"model":model,
            "vector_directory_present":True,"config":config}


def service_status():
    try:
        data = api.health()
        backend = "busy" if data["busy"] else "ready"
    except api.FrontendError:
        backend = "unavailable"
    try:
        frontend = "ready" if ui_ready() else "unavailable"
    except (OSError, ValueError):
        frontend = "unavailable"
    print(f"Backend 127.0.0.1:8000: {backend}\nFrontend 127.0.0.1:8501: {frontend}")
    return backend, frontend


def verify(root, checks):
    require_ports_free()
    before = set((root / RUNS).glob("*/monitoring_smoke_report.json"))
    command = [str(root / CORE_PYTHON), str(root / "run_enterprise_app.py"), "--verify-only", "--no-browser"]
    subprocess.run(command, cwd=root, check=True)
    reports = set((root / RUNS).glob("*/monitoring_smoke_report.json")) - before
    require(len(reports) == 1, "Expected one new monitoring smoke report.")
    report = reports.pop()
    data = json.loads(report.read_text(encoding="utf-8"))
    require(data.get("status") == "passed" and data.get("held_out_questions_used") is False
            and data.get("frontend_http_status") == 200 and data.get("invalid_request_rejected") is True,
            "Real deployment smoke test failed.")
    require_ports_free()
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "data/evaluation/deployment_runs" / run / "deployment_report.json"
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(json.dumps({"status":"passed","run_id":run,"preflight":checks,
                              "smoke_report":str(report.relative_to(root)),
                              "smoke_sha256":hashlib.sha256(report.read_bytes()).hexdigest(),
                              "services_stopped":True,"held_out_questions_used":False},indent=2)+"\n", encoding="utf-8")
    print(f"LOCAL DEPLOYMENT VERIFICATION: PASSED\nReport: {out.relative_to(root)}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("doctor","launch","verify","status"), nargs="?", default="doctor")
    args = parser.parse_args()
    if args.action == "status":
        service_status()
        return
    # Both environments are located by project root, independent of shell activation.
    if args.action in ("launch","verify"):
        require_ports_free()
    checks = doctor(ROOT)
    if args.action == "verify":
        verify(ROOT, checks)
    elif args.action == "launch":
        require_ports_free()
        os.chdir(ROOT)
        command = [str(ROOT / CORE_PYTHON), str(ROOT / "run_enterprise_app.py")]
        os.execv(command[0], command)
    else:
        print("Preflight passed. Use local_deploy.py launch to open the application or verify for a real end-to-end smoke check.")


if __name__ == "__main__":
    try:
        main()
    except (DeploymentError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"DEPLOYMENT STOPPED: {exc}", file=sys.stderr)
        sys.exit(1)

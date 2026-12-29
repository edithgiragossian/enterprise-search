"""Start one loopback API process and one isolated Streamlit process."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser

import frontend_client as api

ROOT = Path(__file__).resolve().parent
UI_PYTHON = ROOT / "data/environment/streamlit_venv/bin/python"
UI_URL = "http://127.0.0.1:8501"
QUESTION = "How long is the validity period for the telemetry driven runbook author certification from the operator training bootcamp?"


def check_port(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(f"Port {port} is already in use. Stop the existing local server first.") from None


def wait_ready(proc, check, label, limit=180):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited before becoming ready. See its local log.")
        try:
            result = check()
            if result:
                return result
        except (api.FrontendError, OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"{label} did not become ready within {limit} seconds. See its local log.")


def ui_ready():
    with build_opener(ProxyHandler({})).open(UI_URL + "/", timeout=2) as response:
        return response.status == 200 and "text/html" in response.headers.get("Content-Type", "")


def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run real HTTP search and answer smoke checks before opening UI.")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Run smoke checks then stop both services without opening a browser.")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Activate the project's existing .venv first.")
    if not UI_PYTHON.is_file():
        raise RuntimeError("Streamlit virtual environment not found. Run the setup script first.")
    check_port(8000)
    check_port(8501)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = ROOT / "data/evaluation/frontend_runs" / run_id
    run.mkdir(parents=True, exist_ok=False)
    print(f"Local run logs: {run.relative_to(ROOT)}", flush=True)
    backend = frontend = None
    with (run/"backend.log").open("w", encoding="utf-8") as bl, (run/"frontend.log").open("w", encoding="utf-8") as fl:
        try:
            print("Starting local AI backend (models load once)...", flush=True)
            backend = subprocess.Popen([sys.executable, "-m", "uvicorn", "enterprise_api:app",
                                        "--host", "127.0.0.1", "--port", "8000", "--workers", "1", "--no-access-log"],
                                       cwd=ROOT, stdout=bl, stderr=subprocess.STDOUT)
            health = wait_ready(backend, api.health, "API")
            print("API ready.", flush=True)
            print("Starting Streamlit frontend...", flush=True)
            env = dict(os.environ, STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
            frontend = subprocess.Popen([str(UI_PYTHON), "-m", "streamlit", "run", "frontend_app.py",
                                          "--server.address", "127.0.0.1", "--server.port", "8501",
                                          "--server.headless", "true", "--server.fileWatcherType", "none",
                                          "--browser.gatherUsageStats", "false"],
                                         cwd=ROOT, env=env, stdout=fl, stderr=subprocess.STDOUT)
            wait_ready(frontend, ui_ready, "Streamlit", limit=90)
            print("Frontend server ready.", flush=True)
            if args.verify or args.verify_only:
                print("Verifying real HTTP search and answer routes...", flush=True)
                search = api.search(QUESTION, 5)
                answer = api.answer(QUESTION)
                if not search["results"] or not answer["sources"] or answer["generation_skipped"]:
                    raise RuntimeError("Real HTTP smoke test did not exercise retrieval and generation.")
                report = {
                    "run_id": run_id, "status": "passed", "api_version": health["version"],
                    "engine_initialisation_ms": health["initialisation_ms"],
                    "search_results": search["result_count"], "search_latency_ms": search["latency_ms"],
                    "answer_claims": len(answer["claims"]), "answer_sources": len(answer["sources"]),
                    "answer_latency_ms": answer["latency_ms"], "frontend_http_status": 200,
                    "held_out_questions_used": False,
                    "interpretation": "Real loopback HTTP smoke test, not browser-interaction or factuality evaluation."
                }
                p = run / "frontend_smoke_report.json"
                p.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
                print(f"Real HTTP search: PASSED ({search['result_count']} results)")
                print(f"Real HTTP answer: PASSED ({len(answer['claims'])} claims, {len(answer['sources'])} sources)")
                print(f"Frontend server: PASSED (HTTP 200)\nReport: {p.relative_to(ROOT)}")
                # Exercise the actual HTTP validation path, then read process-local metrics.
                try:
                    api.request("/v1/search", {"query": ""})
                except api.FrontendError as exc:
                    if "rejected" not in str(exc):
                        raise
                else:
                    raise RuntimeError("Invalid request unexpectedly accepted.")
                metrics = api.monitoring()
                rs = metrics["routes"]["/v1/search"]
                ra = metrics["routes"]["/v1/answer"]
                if (rs["outcomes"]["success"] < 1 or rs["outcomes"]["client_error"] < 1 or
                        ra["outcomes"]["success"] < 1 or metrics["active_requests"] != 0):
                    raise RuntimeError("Monitoring counters do not match real HTTP smoke requests.")
                monitor_report = run / "monitoring_smoke_report.json"
                monitor_report.write_text(json.dumps({
                    "status": "passed", "run_id": run_id, "held_out_questions_used": False,
                    "frontend_http_status": 200, "invalid_request_rejected": True,
                    "search_results": search["result_count"], "answer_claims": len(answer["claims"]),
                    "answer_sources": len(answer["sources"]), "metrics": metrics,
                    "interpretation": "Real loopback monitoring smoke; no factuality or load benchmark."
                }, indent=2) + "\n", encoding="utf-8")
                print("Monitoring counters: PASSED (search, answer, rejected input)")
                print(f"Monitoring report: {monitor_report.relative_to(ROOT)}")

            if args.verify_only:
                print("Verification complete; stopping services.", flush=True)
            else:
                print("\nENTERPRISE SEARCH APPLICATION READY", flush=True)
                print(f"Open: {UI_URL}\nKeep this Terminal open. Press Control-C to stop both servers.", flush=True)
                if not args.no_browser:
                    try:
                        webbrowser.open_new_tab(UI_URL)
                    except Exception:
                        print("Open the local address manually in your browser.")
                while True:
                    if backend.poll() is not None or frontend.poll() is not None:
                        raise RuntimeError("One server stopped unexpectedly. See the local run logs.")
                    time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping local application...", flush=True)
        finally:
            stop(frontend)
            stop(backend)
    print("Both local servers stopped.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, api.FrontendError) as exc:
        print(f"APPLICATION STOPPED: {exc}", file=sys.stderr)
        sys.exit(1)

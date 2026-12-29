"""Bounded, privacy-preserving process-local API observations."""
from collections import deque
from datetime import datetime, timezone
import math
from threading import Lock
from time import monotonic, process_time
from uuid import uuid4
import sys

ROUTES = ("/v1/search", "/v1/answer")
OUTCOMES = ("success", "client_error", "unavailable", "server_error", "other", "aborted")
LATENCY_WINDOW = 100
EVENT_WINDOW = 50
COMPONENTS = ("api_total", "retrieval", "context_construction", "context_and_generation", "model_generation", "total")


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def outcome(status):
    if status is None:
        return "aborted"
    if 200 <= status < 300:
        return "success"
    if status == 503:
        return "unavailable"
    if 400 <= status < 500:
        return "client_error"
    if 500 <= status < 600:
        return "server_error"
    return "other"


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def peak_rss_mib():
    try:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Darwin reports bytes; Linux reports KiB. Avoid guessing elsewhere.
        if sys.platform == "darwin":
            return raw / 1048576
        if sys.platform.startswith("linux"):
            return raw / 1024
    except (ImportError, OSError, ValueError):
        pass
    return None


class RouteStats:
    def __init__(self, window):
        self.started = 0
        self.active = 0
        self.outcomes = dict.fromkeys(OUTCOMES, 0)
        self.success_sum = 0.0
        self.success_max = None
        self.success_samples = deque(maxlen=window)
        self.components = {key: [0, 0.0] for key in COMPONENTS}
        self.insufficient_evidence = 0
        self.generation_skipped = 0

    def view(self):
        n = self.outcomes["success"]
        return {
            "started": self.started, "active": self.active, "completed": sum(self.outcomes.values()),
            "outcomes": dict(self.outcomes),
            "successful_latency_ms": {
                "count": n, "mean": self.success_sum / n if n else None, "max": self.success_max,
                "recent_sample_count": len(self.success_samples),
                "recent_p50": percentile(self.success_samples, .50),
                "recent_p95": percentile(self.success_samples, .95),
            },
            "component_mean_ms": {key: total / count for key, (count, total) in self.components.items() if count},
            "insufficient_evidence": self.insufficient_evidence,
            "generation_skipped": self.generation_skipped,
        }


class ServiceMonitor:
    def __init__(self, latency_window=LATENCY_WINDOW, event_window=EVENT_WINDOW, clock=monotonic):
        if type(latency_window) is not int or not 1 <= latency_window <= LATENCY_WINDOW:
            raise ValueError("Invalid latency window.")
        if type(event_window) is not int or not 1 <= event_window <= EVENT_WINDOW:
            raise ValueError("Invalid event window.")
        self.clock = clock
        self.since = clock()
        self.latency_window = latency_window
        self.event_window = event_window
        self.lock = Lock()
        self.routes = {route: RouteStats(latency_window) for route in ROUTES}
        self.events = deque(maxlen=event_window)
        self.peak_active = 0

    def begin(self, route):
        if route not in ROUTES:
            raise ValueError("Invalid monitored route.")
        token = (route, uuid4().hex, self.clock())
        with self.lock:
            self.routes[route].started += 1
            self.routes[route].active += 1
            self.peak_active = max(self.peak_active, sum(x.active for x in self.routes.values()))
        return token

    def complete(self, token, status, detail=None):
        route, request_id, started = token
        elapsed = max(0.0, (self.clock() - started) * 1000)
        group = outcome(status)
        with self.lock:
            stats = self.routes[route]
            stats.active -= 1
            stats.outcomes[group] += 1
            if group == "success":
                stats.success_sum += elapsed
                stats.success_max = elapsed if stats.success_max is None else max(elapsed, stats.success_max)
                stats.success_samples.append(elapsed)
                if isinstance(detail, dict):
                    values = detail.get("latency_ms", {})
                    if isinstance(values, dict):
                        for key in COMPONENTS:
                            val = values.get(key)
                            if valid_number(val):
                                stats.components[key][0] += 1
                                stats.components[key][1] += val
                    if route == "/v1/answer":
                        stats.insufficient_evidence += int(detail.get("insufficient_evidence") is True)
                        stats.generation_skipped += int(detail.get("generation_skipped") is True)
            # Explicit allowlist: no bodies, query parameters, headers, IPs, document IDs or error messages.
            self.events.append({"request_id": request_id, "route": route, "status": status, "outcome": group,
                                "elapsed_ms": elapsed, "completed_at": datetime.now(timezone.utc).isoformat()})

    def snapshot(self):
        with self.lock:
            routes = {key: stats.view() for key, stats in self.routes.items()}
            return {
                "schema_version": 1, "scope": "process_local_since_startup",
                "uptime_seconds": max(0.0, self.clock() - self.since),
                "process_cpu_seconds": process_time(), "peak_rss_mib": peak_rss_mib(),
                "active_requests": sum(s["active"] for s in routes.values()),
                "peak_active_requests": self.peak_active,
                "latency_window": self.latency_window, "event_window": self.event_window,
                "routes": routes, "recent_requests": [dict(x) for x in reversed(self.events)]
            }


class MetricsMiddleware:
    """Measure fixed POST routes through response transmission, including validation and busy failures."""
    def __init__(self, app, monitor):
        self.app = app
        self.monitor = monitor

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in ROUTES:
            await self.app(scope, receive, send)
            return
        token = self.monitor.begin(scope["path"])
        status = None
        finished = False
        error = False

        async def observed_send(message):
            nonlocal status, finished
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                message = {**message, "headers": headers + [(b"x-request-id", token[1].encode("ascii"))]}
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True

        try:
            await self.app(scope, receive, observed_send)
        except Exception:
            error = True
            raise
        finally:
            # A response not fully sent is aborted, unless an unhandled failure happened before headers.
            final_status = status if finished else (500 if error and status is None else None)
            state = scope.get("state", {})
            detail = state.get("monitor_detail") if isinstance(state, dict) else None
            self.monitor.complete(token, final_status, detail)

"""Regression tests for privacy, accounting, bounded metrics and API integration."""
import asyncio
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from enterprise_api import create_app, MAX_BODY_BYTES
from service_monitor import ServiceMonitor, MetricsMiddleware, ROUTES
from test_enterprise_api import FakeEngine


class MonitorTests(unittest.TestCase):
    def test_empty(self):
        m = ServiceMonitor().snapshot()
        self.assertEqual(m["active_requests"], 0)
        self.assertEqual(m["recent_requests"], [])
        self.assertIsNone(m["routes"][ROUTES[0]]["successful_latency_ms"]["recent_p95"])

    def test_accounting(self):
        m = ServiceMonitor()
        token = m.begin(ROUTES[0])
        self.assertEqual(m.snapshot()["active_requests"], 1)
        m.complete(token, 200)
        r = m.snapshot()["routes"][ROUTES[0]]
        self.assertEqual((r["started"], r["completed"], r["active"]), (1, 1, 0))
        self.assertEqual(r["outcomes"]["success"], 1)

    def test_bounded_window_percentiles(self):
        time = [0.0]
        m = ServiceMonitor(latency_window=3, event_window=2, clock=lambda: time[0])
        for ms in (10, 20, 30, 40, 50):
            t = m.begin(ROUTES[0]); time[0] += ms/1000; m.complete(t, 200)
        snap = m.snapshot()
        lat = snap["routes"][ROUTES[0]]["successful_latency_ms"]
        self.assertEqual(lat["count"], 5)
        self.assertEqual(lat["recent_sample_count"], 3)
        self.assertAlmostEqual(lat["mean"], 30)
        self.assertAlmostEqual(lat["recent_p50"], 40)
        self.assertAlmostEqual(lat["recent_p95"], 50)
        self.assertEqual(len(snap["recent_requests"]), 2)

    def test_error_outcomes_excluded_from_success_latency(self):
        m = ServiceMonitor()
        for status in (422, 503, 500, None, 307, 200):
            m.complete(m.begin(ROUTES[0]), status)
        r = m.snapshot()["routes"][ROUTES[0]]
        self.assertEqual(set(r["outcomes"].values()), {1})
        self.assertEqual(r["successful_latency_ms"]["count"], 1)

    def test_privacy_and_components(self):
        m = ServiceMonitor()
        m.complete(m.begin(ROUTES[1]), 200, {"secret":"PRIVATE", "latency_ms":{"model_generation":5,"SECRET":100,"total":float("nan")},
                                             "insufficient_evidence":True,"generation_skipped":True})
        info = m.snapshot()
        r = info["routes"][ROUTES[1]]
        self.assertEqual(r["component_mean_ms"], {"model_generation":5})
        self.assertEqual(r["insufficient_evidence"], 1)
        self.assertEqual(r["generation_skipped"], 1)
        self.assertNotIn("SECRET", json.dumps(info))
        self.assertNotIn("PRIVATE", json.dumps(info))

    def test_snapshot_independence(self):
        m = ServiceMonitor()
        m.complete(m.begin(ROUTES[0]), 200)
        view = m.snapshot()
        view["routes"][ROUTES[0]]["outcomes"]["success"] = 999
        view["recent_requests"][0]["route"] = "changed"
        self.assertEqual(m.snapshot()["routes"][ROUTES[0]]["outcomes"]["success"], 1)
        self.assertEqual(m.snapshot()["recent_requests"][0]["route"], ROUTES[0])

    def test_concurrent_updates(self):
        m = ServiceMonitor()
        def work(_):
            m.complete(m.begin(ROUTES[0]), 200)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(work, range(200)))
        r = m.snapshot()["routes"][ROUTES[0]]
        self.assertEqual((r["started"], r["completed"], r["active"]), (200,200,0))
        self.assertEqual(r["successful_latency_ms"]["recent_sample_count"], 100)

    def test_aborted_response(self):
        m = ServiceMonitor()
        async def app(scope, receive, send):
            return None
        async def unused(*args):
            return None
        asyncio.run(MetricsMiddleware(app,m)({"type":"http","method":"POST","path":ROUTES[0]},unused,unused))
        self.assertEqual(m.snapshot()["routes"][ROUTES[0]]["outcomes"]["aborted"],1)

    def test_unhandled_exception(self):
        m = ServiceMonitor()
        async def app(scope,receive,send):
            raise RuntimeError("private")
        async def unused(*args):
            return None
        with self.assertRaises(RuntimeError):
            asyncio.run(MetricsMiddleware(app,m)({"type":"http","method":"POST","path":ROUTES[0]},unused,unused))
        self.assertEqual(m.snapshot()["routes"][ROUTES[0]]["outcomes"]["server_error"],1)


class MonitorAPITests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.app = create_app(lambda:self.engine, allowed_hosts=("testserver",))
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def metrics(self):
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_success_ids_and_privacy(self):
        a = self.client.post("/v1/search?secret=HIDE",json={"query":"PRIVATE_QUERY"})
        b = self.client.post("/v1/answer",json={"question":"PRIVATE_QUESTION"})
        self.assertEqual(a.status_code,200);self.assertEqual(b.status_code,200)
        ids={a.headers["x-request-id"], b.headers["x-request-id"]}
        self.assertEqual(len(ids),2)
        s=self.metrics()
        self.assertEqual({x["request_id"] for x in s["recent_requests"]},ids)
        self.assertEqual(s["routes"][ROUTES[0]]["completed"],1)
        self.assertEqual(s["routes"][ROUTES[1]]["completed"],1)
        content=json.dumps(s)
        for secret in ("HIDE","PRIVATE_QUERY","PRIVATE_QUESTION","/private/local/path", "Training handbook"):
            self.assertNotIn(secret,content)

    def test_validation_and_oversize(self):
        self.assertEqual(self.client.post("/v1/search",json={"query":""}).status_code,422)
        self.assertEqual(self.client.post("/v1/search",content=b"x"*(MAX_BODY_BYTES+1)).status_code,413)
        s=self.metrics()["routes"][ROUTES[0]]
        self.assertEqual(s["outcomes"]["client_error"],2)
        self.assertEqual(s["successful_latency_ms"]["count"],0)

    def test_busy_and_server_failure(self):
        lock=self.app.state.service.lock
        lock.acquire()
        try:
            self.assertEqual(self.client.post("/v1/answer",json={"question":"q"}).status_code,503)
        finally:
            lock.release()
        self.engine.error=RuntimeError("not logged")
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q"}).status_code,500)
        s=self.metrics()["routes"][ROUTES[1]]
        self.assertEqual((s["outcomes"]["unavailable"],s["outcomes"]["server_error"]),(1,1))

    def test_health_and_unknown_paths_excluded(self):
        self.client.get("/health");self.client.get("/metrics")
        self.client.post("/unknown",json={})
        self.assertEqual(self.metrics()["recent_requests"],[])

    def test_insufficient_evidence(self):
        self.engine.no_evidence=True
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q"}).status_code,200)
        s=self.metrics()["routes"][ROUTES[1]]
        self.assertEqual((s["insufficient_evidence"],s["generation_skipped"]),(1,1))

    def test_untrusted_host_excluded(self):
        self.assertEqual(self.client.post("/v1/answer",headers={"host":"bad.example"},json={"question":"q"}).status_code,400)
        self.assertEqual(self.metrics()["recent_requests"],[])


if __name__ == "__main__":
    unittest.main()

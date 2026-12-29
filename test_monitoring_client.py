"""Monitoring client schema tests, shared with isolated UI checks."""
import unittest
from unittest.mock import patch
import frontend_client as api
from service_monitor import ServiceMonitor, ROUTES


def monitor_fixture():
    m = ServiceMonitor()
    m.complete(m.begin(ROUTES[0]), 200)
    m.complete(m.begin(ROUTES[1]), 200, {"insufficient_evidence":True})
    m.complete(m.begin(ROUTES[1]), 422)
    return {**m.snapshot(), "engine_busy":False, "engine_initialisation_ms":100.0}


class MonitoringClientTests(unittest.TestCase):
    def test_valid_snapshot(self):
        with patch.object(api,"request",return_value=monitor_fixture()) as req:
            snap=api.monitoring()
            self.assertEqual(snap["routes"][ROUTES[1]]["completed"],2)
            req.assert_called_once_with("/metrics",timeout=3)
    def test_invalid_counts(self):
        d=monitor_fixture();d["routes"][ROUTES[0]]["completed"]=8
        with patch.object(api,"request",return_value=d),self.assertRaises(api.FrontendError):
            api.monitoring()
    def test_invalid_sample_count(self):
        d=monitor_fixture();d["routes"][ROUTES[0]]["successful_latency_ms"]["recent_sample_count"]=100
        with patch.object(api,"request",return_value=d),self.assertRaises(api.FrontendError):
            api.monitoring()
    def test_unknown_route(self):
        d=monitor_fixture();d["routes"]["private"]={}
        with patch.object(api,"request",return_value=d),self.assertRaises(api.FrontendError):
            api.monitoring()


if __name__=="__main__":
    unittest.main()

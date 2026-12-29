"""Streamlit monitoring-mode tests in the isolated frontend environment."""
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
import frontend_client as api
from test_frontend_client import health_result
from test_monitoring_client import monitor_fixture

APP = str(Path(__file__).with_name("frontend_app.py").resolve())


class MonitoringUITests(unittest.TestCase):
    def dashboard(self):
        at=AppTest.from_file(APP,default_timeout=60).run()
        self.assertFalse(at.exception)
        at.radio(key="mode").set_value("System monitoring").run()
        self.assertFalse(at.exception,str(at.exception))
        return at

    def test_dashboard(self):
        with patch.object(api,"health",return_value=health_result()), patch.object(api,"monitoring",return_value=monitor_fixture()) as call:
            at=self.dashboard()
            values={m.label:str(m.value) for m in at.metric}
            self.assertEqual(values["Completed requests"],"3")
            self.assertEqual(values["Successful requests"],"2")
            self.assertEqual(values["Server errors"],"0")
            self.assertEqual(values["Insufficient evidence reported"],"1")
            self.assertFalse(at.text_area)
            self.assertTrue(call.called)

    def test_refresh(self):
        with patch.object(api,"health",return_value=health_result()), patch.object(api,"monitoring",return_value=monitor_fixture()) as call:
            at=self.dashboard()
            n=call.call_count
            at.button(key="refresh_metrics").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(call.call_count,n+1)

    def test_snapshot_error(self):
        with patch.object(api,"health",return_value=health_result()), patch.object(api,"monitoring",side_effect=api.FrontendError("Metrics unavailable")):
            at=self.dashboard()
            self.assertTrue(any("Metrics unavailable" in e.value for e in at.error))


if __name__=="__main__":
    unittest.main()

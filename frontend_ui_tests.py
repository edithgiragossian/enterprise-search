"""Streamlit AppTest checks in the separate frontend environment."""
import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
import frontend_client as api
from test_frontend_client import health_result, answer_result, search_result

APP = str(Path(__file__).with_name("frontend_app.py").resolve())


class StreamlitTests(unittest.TestCase):
    def page(self):
        app = AppTest.from_file(APP, default_timeout=15).run()
        self.assertFalse(app.exception, str(app.exception))
        return app

    def button(self, at, label):
        return next(b for b in at.button if b.label == label)

    def visible_text(self, at):
        return "\n".join(str(x.value) for x in at.text)

    def test_initial_view(self):
        with patch.object(api, "health", return_value=health_result()):
            at = self.page()
            self.assertTrue(any(x.value == "Enterprise Search & RAG" for x in at.title))
            self.assertTrue(any("Local API connected" in x.value for x in at.sidebar.success))

    def test_answer_submission(self):
        with patch.object(api, "health", return_value=health_result()), patch.object(api, "answer", return_value=answer_result()) as call:
            at = self.page()
            at.text_area(key="query").set_value("How long?")
            self.button(at, "Generate answer").click().run()
            self.assertFalse(at.exception, str(at.exception))
            self.assertIn("Valid for 18 months.", self.visible_text(at))
            self.assertIn("Certification is valid for 18 months.", self.visible_text(at))
            call.assert_called_once_with("How long?", "", "")

    def test_search_submission(self):
        with patch.object(api, "health", return_value=health_result()), patch.object(api, "search", return_value=search_result()) as call:
            at = self.page()
            at.radio(key="mode").set_value("Document search").run()
            at.text_area(key="query").set_value("certification")
            self.button(at, "Search documents").click().run()
            self.assertFalse(at.exception, str(at.exception))
            self.assertIn("Training handbook", self.visible_text(at))
            call.assert_called_once_with("certification", 5, "", "")

    def test_offline(self):
        with patch.object(api, "health", side_effect=api.FrontendError("offline")):
            at = self.page()
            self.assertTrue(any("API offline" in x.value for x in at.sidebar.error))
            self.assertTrue(self.button(at, "Generate answer").disabled)

    def test_busy(self):
        with patch.object(api, "health", return_value=dict(health_result(), busy=True)):
            at = self.page()
            self.assertTrue(self.button(at, "Generate answer").disabled)

    def test_error_clears_prior_result(self):
        with patch.object(api, "health", return_value=health_result()), patch.object(api, "answer", side_effect=[answer_result(), api.FrontendError("Engine busy")]):
            at = self.page()
            at.text_area(key="query").set_value("How long?")
            self.button(at, "Generate answer").click().run()
            self.assertIn("Valid for 18 months.", self.visible_text(at))
            at.text_area(key="query").set_value("Another question")
            self.button(at, "Generate answer").click().run()
            self.assertFalse(at.exception, str(at.exception))
            self.assertTrue(any("Engine busy" in x.value for x in at.error))
            self.assertNotIn("Valid for 18 months.", self.visible_text(at))


if __name__ == "__main__":
    unittest.main()

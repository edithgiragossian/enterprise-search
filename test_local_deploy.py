"""Local deployment preflight tests without model downloads or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
from unittest.mock import patch
import local_deploy as d


CONFIG = """[server]
address = "127.0.0.1"
port = 8501
headless = true
fileWatcherType = "none"
[browser]
serverAddress = "127.0.0.1"
gatherUsageStats = false
"""


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def make_config(self, text=CONFIG):
        p=self.root/"config.toml";p.write_text(text)
        return p

    def test_good_config(self):
        self.assertEqual(d.validate_config(self.make_config())["frontend_port"],8501)

    def test_public_binding_rejected(self):
        with self.assertRaises(d.DeploymentError):
            d.validate_config(self.make_config(CONFIG.replace("127.0.0.1","0.0.0.0")))

    def test_telemetry_rejected(self):
        with self.assertRaises(d.DeploymentError):
            d.validate_config(self.make_config(CONFIG.replace("gatherUsageStats = false","gatherUsageStats = true")))

    def test_xsrf_rejected(self):
        with self.assertRaises(d.DeploymentError):
            d.validate_config(self.make_config(CONFIG.replace("headless = true","headless = true\nenableXsrfProtection = false")))

    def test_good_model(self):
        p=self.root/"model.gguf";p.write_bytes(b"GGUFfake")
        expected=hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(d.hash_model(p,expected)["size_bytes"],8)

    def test_bad_model_checksum(self):
        p=self.root/"model.gguf";p.write_bytes(b"GGUFfake")
        with self.assertRaises(d.DeploymentError): d.hash_model(p)

    def test_bad_model_header(self):
        p=self.root/"model.gguf";p.write_bytes(b"notgguf")
        with self.assertRaises(d.DeploymentError): d.hash_model(p)

    def test_environment_lock(self):
        path=self.root/"env/bin/python";path.parent.mkdir(parents=True);path.touch()
        (self.root/"requirements.txt").write_text("a==1\nb==2\n")
        info={"prefix":str(self.root/"env"),"python":"3.12.10","system":"Darwin","machine":"x86_64"}
        with patch.object(d,"capture",side_effect=[json.dumps(info),"b==2\na==1\n","No broken requirements found."]):
            self.assertEqual(d.environment_check(self.root,Path("env/bin/python"),Path("env"),Path("requirements.txt"))["locked_packages"],2)

    def test_changed_package_rejected(self):
        path=self.root/"env/bin/python";path.parent.mkdir(parents=True);path.touch()
        (self.root/"requirements.txt").write_text("a==1\n")
        info={"prefix":str(self.root/"env"),"python":"3.12.10","system":"Darwin","machine":"x86_64"}
        with patch.object(d,"capture",side_effect=[json.dumps(info),"a==2\n"]), self.assertRaises(d.DeploymentError):
            d.environment_check(self.root,Path("env/bin/python"),Path("env"),Path("requirements.txt"))

    def test_wrong_environment_rejected(self):
        path=self.root/"env/bin/python";path.parent.mkdir(parents=True);path.touch()
        (self.root/"requirements.txt").write_text("a==1\n")
        with patch.object(d,"capture",return_value=json.dumps({"prefix":"/wrong"})), self.assertRaises(d.DeploymentError):
            d.environment_check(self.root,Path("env/bin/python"),Path("env"),Path("requirements.txt"))

    def test_occupied_port_rejected(self):
        with patch.object(d,"port_in_use",side_effect=[False,True]), self.assertRaises(d.DeploymentError):
            d.require_ports_free()

    def test_free_ports(self):
        with patch.object(d,"port_in_use",return_value=False) as mock:
            d.require_ports_free()
            self.assertEqual(mock.call_count,2)

    def test_status_offline(self):
        with patch.object(d.api,"health",side_effect=d.api.FrontendError("offline")), patch.object(d,"ui_ready",return_value=False):
            self.assertEqual(d.service_status(),("unavailable","unavailable"))


if __name__=="__main__":
    unittest.main()

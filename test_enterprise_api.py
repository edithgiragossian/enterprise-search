"""Offline API contract, lifecycle and error tests; no models or network required."""
import sqlite3
from threading import get_ident
import unittest
from types import SimpleNamespace
from fastapi.testclient import TestClient
from enterprise_api import create_app, MAX_BODY_BYTES

TEXT="The runbook certification is valid for 18 months."


def fake_evidence():
    return {"rank":1,"score":4.0,"reranker_score":4.0,"chunk_id":"c1","document_id":"d1",
            "title":"Training handbook","source":"confluence","document_types":["policy"],
            "file_path":"/private/local/path.json","character_start":100,
            "character_end":100+len(TEXT),"text":TEXT}


class FakeEngine:
    def __init__(self):
        self.config=SimpleNamespace(score_threshold=None)
        self.retrieval_engine=self
        self.initialisation_ms=12.0
        self.opened=False
        self.closed=False
        self.calls=[]
        self.error=None
        self.no_evidence=False
        self.bad_ref=False
    def __enter__(self):
        self.opened=True;return self
    def __exit__(self,*args):
        self.closed=True;return False
    def search(self,query,**kwargs):
        self.calls.append(("search",query,kwargs))
        if self.error:raise self.error
        return {"result_count":1,"results":[fake_evidence()],"latency_ms":{"total":2.5}}
    def answer(self,question,**kwargs):
        self.calls.append(("answer",question,kwargs))
        if self.error:raise self.error
        evidence=[] if self.no_evidence else [{**fake_evidence(),"evidence_reference":"E1"}]
        claims=[] if self.no_evidence else [{"text":"Valid for 18 months.","references":["E9" if self.bad_ref else "E1"]}]
        return {"answer":"Insufficient evidence." if self.no_evidence else "Valid for 18 months. [E1]",
                "structured_output":{"claims":claims,"insufficient_evidence":self.no_evidence},
                "context":{"selected_evidence":evidence,"prompt":"PRIVATE"},
                "generation_skipped":self.no_evidence,"latency_ms":{"total":5.0}}


class APIContractTests(unittest.TestCase):
    def setUp(self):
        self.engine=FakeEngine()
        self.app=create_app(lambda:self.engine,allowed_hosts=("testserver",))
        self.client=TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
    def test_lifespan(self):
        self.assertTrue(self.engine.opened)
        self.assertFalse(self.engine.closed)
    def test_shutdown(self):
        e=FakeEngine()
        with TestClient(create_app(lambda:e,allowed_hosts=("testserver",))) as c:
            self.assertEqual(c.get("/health").status_code,200)
        self.assertTrue(e.closed)
    def test_health(self):
        r=self.client.get("/health")
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["status"],"ready")
        self.assertFalse(r.json()["busy"])
    def test_openapi(self):
        r=self.client.get("/openapi.json")
        self.assertIn("/v1/answer",r.json()["paths"])
        self.assertIn("/v1/search",r.json()["paths"])
    def test_search(self):
        r=self.client.post("/v1/search",json={"query":" certification ","top_k":3,"document_type":"policy","document_id":"d1"})
        self.assertEqual(r.status_code,200,r.text)
        j=r.json()
        self.assertEqual(j["query"],"certification")
        self.assertEqual(j["result_count"],1)
        self.assertEqual(self.engine.calls[-1][2]["top_k"],3)
        self.assertEqual(self.engine.calls[-1][2]["document_id"],"d1")
        self.assertNotIn("file_path",j["results"][0])
        self.assertIn("api_total",j["latency_ms"])
    def test_search_bounds(self):
        for k in (0,21,True,"5"):
            self.assertEqual(self.client.post("/v1/search",json={"query":"x","top_k":k}).status_code,422)
    def test_invalid_query(self):
        for q in (" ","",17,"x"*4001):
            self.assertEqual(self.client.post("/v1/search",json={"query":q}).status_code,422)
    def test_unknown_fields(self):
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q","unexpected":1}).status_code,422)
    def test_invalid_filter(self):
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q","document_id":" "}).status_code,422)
    def test_answer(self):
        r=self.client.post("/v1/answer",json={"question":"How long?","document_id":"d1"})
        self.assertEqual(r.status_code,200,r.text)
        j=r.json()
        self.assertEqual(j["claims"][0]["references"],["E1"])
        self.assertEqual(j["sources"][0]["reference"],"E1")
        self.assertTrue(j["sources"][0]["cited"])
        self.assertEqual(j["citation_review_mode"],"advisory_exact_excerpts_only")
        self.assertEqual(j["citation_review"][0]["citations"][0]["assessment"],"review_required")
        for x in j["citation_review"][0]["citations"][0]["excerpts"]:
            self.assertEqual(TEXT[x["start"]:x["end"]],x["text"])
        self.assertNotIn("file_path",j["sources"][0])
        self.assertNotIn("PRIVATE",r.text)
        self.assertEqual(self.engine.calls[-1][2]["document_id"],"d1")
    def test_no_evidence(self):
        self.engine.no_evidence=True
        r=self.client.post("/v1/answer",json={"question":"unknown"})
        self.assertEqual(r.status_code,200)
        j=r.json()
        self.assertTrue(j["generation_skipped"])
        self.assertTrue(j["insufficient_evidence"])
        self.assertEqual(j["claims"],[])
        self.assertEqual(j["sources"],[])
    def test_unknown_citation(self):
        self.engine.bad_ref=True
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q"}).status_code,500)
    def test_busy(self):
        lock=self.app.state.service.lock
        lock.acquire()
        try:
            self.assertTrue(self.client.get("/health").json()["busy"])
            r=self.client.post("/v1/answer",json={"question":"q"})
            self.assertEqual(r.status_code,503)
            self.assertEqual(r.headers["retry-after"],"2")
            self.assertEqual(self.client.post("/v1/search",json={"query":"q"}).status_code,503)
        finally:lock.release()
        self.assertEqual(self.client.post("/v1/search",json={"query":"q"}).status_code,200)
    def test_engine_value_error(self):
        self.engine.error=ValueError("/private/path")
        r=self.client.post("/v1/search",json={"query":"q"})
        self.assertEqual(r.status_code,422)
        self.assertNotIn("/private/path",r.text)
    def test_engine_failure_releases_lock(self):
        self.engine.error=RuntimeError("/private/path")
        r=self.client.post("/v1/answer",json={"question":"q"})
        self.assertEqual(r.status_code,500)
        self.assertNotIn("/private/path",r.text)
        self.engine.error=None
        self.assertEqual(self.client.post("/v1/answer",json={"question":"q"}).status_code,200)
    def test_body_limit(self):
        r=self.client.post("/v1/search",content=b"x"*(MAX_BODY_BYTES+1))
        self.assertEqual(r.status_code,413)
    def test_invalid_host(self):
        r=self.client.get("/health",headers={"host":"evil.example"})
        self.assertEqual(r.status_code,400)


class ThreadBoundEngine(FakeEngine):
    """SQLite's same-thread guard reproduces the local-store threading risk."""
    def __init__(self):
        super().__init__()
        self.owner = get_ident()
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("CREATE TABLE evidence (value TEXT)")
        self.connection.execute("INSERT INTO evidence VALUES ('available')")
        self.events = [("init", get_ident())]

    def _check(self, event):
        self.events.append((event, get_ident()))
        if get_ident() != self.owner:
            raise RuntimeError("Incorrect engine thread.")
        if self.connection.execute("SELECT value FROM evidence").fetchone() != ("available",):
            raise RuntimeError("SQLite check failed.")

    def __enter__(self):
        self._check("enter")
        return super().__enter__()

    def search(self, query, **kwargs):
        self._check("search")
        return super().search(query, **kwargs)

    def answer(self, question, **kwargs):
        self._check("answer")
        return super().answer(question, **kwargs)

    def __exit__(self, *args):
        self._check("close")
        self.connection.close()
        return super().__exit__(*args)


class ThreadOwnershipTests(unittest.TestCase):
    def test_thread_affine_engine_lifecycle(self):
        created = []

        def factory():
            e = ThreadBoundEngine()
            created.append(e)
            return e

        with TestClient(create_app(factory, allowed_hosts=("testserver",))) as c:
            self.assertEqual(c.get("/health").status_code, 200)
            for _ in range(2):
                r = c.post("/v1/search", json={"query": "certification"})
                self.assertEqual(r.status_code, 200, r.text)
                r = c.post("/v1/answer", json={"question": "How long?"})
                self.assertEqual(r.status_code, 200, r.text)

        self.assertEqual(len(created), 1)
        e = created[0]
        self.assertTrue(e.closed)
        self.assertEqual([name for name, _ in e.events],
                         ["init", "enter", "search", "answer", "search", "answer", "close"])
        self.assertEqual({thread for _, thread in e.events}, {e.owner})
        self.assertNotEqual(e.owner, get_ident())


if __name__=="__main__":
    unittest.main()

"""Offline client contract and input validation tests."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import frontend_client as api

PASSAGE = "Certification is valid for 18 months."

def source():
    return {"reference":"E1", "title":"Training handbook", "source":"confluence",
            "document_id":"d1", "chunk_id":"c1", "document_types":["policy"],
            "text":PASSAGE, "rank":1, "reranker_score":2.8,
            "character_start":100, "character_end":100+len(PASSAGE), "cited":True}

def search_result(q="certification"):
    return {"query":q, "result_count":1, "results":[dict(source(), reference=None, cited=False)],
            "latency_ms":{"api_total":12.0}}

def answer_result(q="How long?"):
    claim={"text":"Valid for 18 months.", "references":["E1"]}
    span={"start":0,"end":len(PASSAGE),"text":PASSAGE,"missing_quantity_tokens":[]}
    citation={"reference":"E1","document_id":"d1","chunk_id":"c1","assessment":"review_required",
              "excerpts":[span],"absent_passage_quantity_tokens":[]}
    return {"question":q,"answer":"Valid for 18 months. [E1]", "claims":[claim],
            "sources":[source()], "citation_review":[{"claim_index":0,"citations":[citation]}],
            "insufficient_evidence":False,"generation_skipped":False,
            "citation_review_mode":"advisory_exact_excerpts_only","latency_ms":{"api_total":34.0}}

def health_result():
    return {"status":"ready","mode":"local-development","version":"0.1.0","busy":False,"initialisation_ms":100.0}


class ClientTests(unittest.TestCase):
    def test_health(self):
        with patch.object(api,"request",return_value=health_result()) as req:
            self.assertFalse(api.health()["busy"])
            req.assert_called_once_with("/health",timeout=3)
    def test_invalid_health(self):
        with patch.object(api,"request",return_value={}):
            with self.assertRaises(api.FrontendError): api.health()
    def test_search_payload(self):
        with patch.object(api,"request",return_value=search_result()) as req:
            self.assertEqual(api.search(" certification ",3,"policy","d1")["result_count"],1)
            req.assert_called_once_with("/v1/search",{"query":"certification","top_k":3,"document_type":"policy","document_id":"d1"})
    def test_answer_payload(self):
        with patch.object(api,"request",return_value=answer_result()) as req:
            self.assertEqual(api.answer("How long?"," ","")["claims"][0]["references"],["E1"])
            req.assert_called_once_with("/v1/answer",{"question":"How long?"})
    def test_invalid_input(self):
        with patch.object(api,"request") as req:
            for q in (""," ",None,"x"*4001):
                with self.subTest(q=str(q)[:10]),self.assertRaises(api.FrontendError):
                    api.answer(q)
            req.assert_not_called()
    def test_top_k(self):
        for value in (0,21,True,"5"):
            with self.assertRaises(api.FrontendError): api.search("q",value)
    def test_invalid_filter(self):
        for value in (True,"x"*301):
            with self.assertRaises(api.FrontendError): api.filters(value,None)
    def test_empty_search(self):
        with patch.object(api,"request",return_value={"query":"q","result_count":0,"results":[],"latency_ms":{}}):
            self.assertEqual(api.search("q")["results"],[])
    def test_bad_count(self):
        data=search_result();data["result_count"]=2
        with patch.object(api,"request",return_value=data),self.assertRaises(api.FrontendError):
            api.search("certification")
    def test_bad_evidence_offsets(self):
        data=search_result();data["results"][0]["character_end"]+=1
        with patch.object(api,"request",return_value=data),self.assertRaises(api.FrontendError):
            api.search("certification")
    def test_invalid_citation(self):
        data=answer_result();data["claims"][0]["references"]=["E9"]
        with patch.object(api,"request",return_value=data),self.assertRaises(api.FrontendError):
            api.answer("How long?")
    def test_invalid_excerpt(self):
        data=answer_result();data["citation_review"][0]["citations"][0]["excerpts"][0]["text"]="fabricated"
        with patch.object(api,"request",return_value=data),self.assertRaises(api.FrontendError):
            api.answer("How long?")
    def test_invalid_review_index(self):
        data=answer_result();data["citation_review"][0]["claim_index"]=1
        with patch.object(api,"request",return_value=data),self.assertRaises(api.FrontendError):
            api.answer("How long?")
    def test_unknown_api_route(self):
        with self.assertRaises(api.FrontendError): api.request("https://example.org")
    def test_no_evidence(self):
        data=answer_result()
        data.update(answer="Insufficient evidence.",claims=[],sources=[],citation_review=[],
                    generation_skipped=True,insufficient_evidence=True)
        with patch.object(api,"request",return_value=data):
            self.assertTrue(api.answer("How long?")["generation_skipped"])


if __name__=="__main__":
    unittest.main()

"""Regression tests for local cross-encoder retrieval (no network required)."""
import copy
import hashlib
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import reranker as r

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/processed/chunks/fixed_v2_B.jsonl'
INDEX = ROOT / 'data/processed/bm25_fixed_v2_B.sqlite'


def candidate(rank=1, chunk_id='a', text='A rollback restores the previous version.'):
    return dict(rank=rank, score=0.01, chunk_id=chunk_id,
                document_id='doc', title='Runbook', text=text,
                semantic_rank=rank, bm25_rank=None, document_types=['runbook'])


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.items = [candidate(1, 'a'), candidate(2, 'b'), candidate(3, 'c')]

    def test_order(self):
        self.assertEqual([x['chunk_id'] for x in r.rank_candidates(self.items, [1, 3, 2], 3)], ['b', 'c', 'a'])

    def test_ties(self):
        self.assertEqual([x['chunk_id'] for x in r.rank_candidates(self.items, [1, 1, 1], 3)], ['a', 'b', 'c'])

    def test_preservation(self):
        original = copy.deepcopy(self.items)
        result = r.rank_candidates(self.items, [1, 3, 2], 1)[0]
        self.assertEqual(result['rrf_rank'], 2)
        self.assertEqual(result['rrf_score'], 0.01)
        self.assertEqual(result['rank_change'], 1)
        self.assertEqual(result['score'], 3)
        self.assertEqual(result['semantic_rank'], 2)
        result['document_types'].append('other')
        self.assertEqual(self.items, original)

    def test_threshold_inclusive(self):
        self.assertEqual(len(r.rank_candidates(self.items, [-1, 0, 1], 3, 0)), 2)

    def test_all_rejected(self):
        self.assertEqual(r.rank_candidates(self.items, [-1, -2, -3], 3, 0), [])

    def test_empty(self):
        self.assertEqual(r.rank_candidates([], [], 5), [])

    def test_top_k(self):
        self.assertEqual(len(r.rank_candidates(self.items, [1, 2, 3], 1)), 1)

    def test_invalid_top_k(self):
        for value in (0, -1, 101, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.rank_candidates(self.items, [1, 2, 3], value)

    def test_invalid_scores(self):
        for value in (float('nan'), float('inf'), True, '1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.rank_candidates(self.items, [value, 2, 3], 3)

    def test_score_count(self):
        with self.assertRaises(ValueError):
            r.rank_candidates(self.items, [1], 3)

    def test_invalid_threshold(self):
        for value in (float('nan'), float('inf'), True, '0'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.validate_threshold(value)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            r.validate_candidates([candidate(), candidate(2)])

    def test_rank_gap(self):
        with self.assertRaises(ValueError):
            r.validate_candidates([candidate(2)])

    def test_missing_field(self):
        item = candidate()
        del item['text']
        with self.assertRaises(ValueError):
            r.validate_candidates([item])

    def test_empty_text(self):
        with self.assertRaises(ValueError):
            r.validate_candidates([candidate(text=' ')])

    def test_invalid_query(self):
        for value in (None, 123, '', ' ', 'x'*10001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.validate_query(value)

    def test_query_strip(self):
        self.assertEqual(r.validate_query(' rollback '), 'rollback')


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = r.CrossEncoderReranker()
        cls.addClassCleanup(cls.model.close)

    def test_cpu(self):
        self.assertTrue(all(p.device.type == 'cpu' for p in self.model.model.parameters()))
        self.assertFalse(self.model.model.training)

    def test_checksum(self):
        self.assertEqual(self.model.weights_sha256, r.EXPECTED_WEIGHTS_SHA256)

    def test_relevance_smoke(self):
        items = [candidate(), candidate(2, 'b', 'Annual leave is twenty days.')]
        scores = self.model.score('How do I rollback?', items)['scores']
        self.assertGreater(scores[0], scores[1])

    def test_empty(self):
        self.assertEqual(self.model.score('rollback', [])['scores'], [])

    def test_budget(self):
        budget = self.model.validate_query_budget('rollback')
        self.assertEqual(sum(budget.values()), self.model.max_length)

    def test_oversized_query(self):
        with self.assertRaises(ValueError):
            self.model.validate_query_budget('word '*600)

    def test_truncation(self):
        response = self.model.score('rollback', [candidate(text='word '*800)])
        self.assertEqual(response['truncated_pairs'], 1)
        self.assertGreater(response['pair_token_counts'][0], 512)
        self.assertTrue(math.isfinite(response['scores'][0]))

    def test_batch_consistency(self):
        items = [candidate(), candidate(2, 'b', 'Annual leave policy')]
        first = self.model.score('rollback', items)['scores']
        with patch.object(self.model, 'batch_size', 2):
            second = self.model.score('rollback', items)['scores']
        for a, b in zip(first, second):
            self.assertTrue(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-4))

    def test_inference_failure(self):
        with patch.object(self.model.model, 'forward', side_effect=RuntimeError('injected')):
            with self.assertRaises(r.RerankingError):
                self.model.score('rollback', [candidate()])
        self.assertEqual(len(self.model.score('rollback', [candidate()])['scores']), 1)

    def test_invalid_batch(self):
        for value in (0, 33, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.CrossEncoderReranker(batch_size=value)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index_hash = r.sha256_file(INDEX)
        cls.source_hash = r.sha256_file(SOURCE)
        cls.engine = r.RerankedSearchEngine()
        cls.addClassCleanup(cls.engine.close)
        with SOURCE.open(encoding='utf-8') as f:
            cls.chunks = {x['chunk_id']: x for x in map(json.loads, f)}
        cls.response = cls.engine.search('rollback')

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        if r.sha256_file(INDEX) != cls.index_hash or r.sha256_file(SOURCE) != cls.source_hash:
            raise AssertionError('Source or BM25 index changed')

    def test_counts(self):
        x = self.response
        self.assertEqual(x['result_count'], 5)
        self.assertEqual(x['candidate_statistics']['reranked_candidates'], 20)
        self.assertEqual(x['unique_document_count'], len({y['document_id'] for y in x['results']}))

    def test_order_and_unique(self):
        results = self.response['results']
        self.assertEqual([x['rank'] for x in results], list(range(1, 6)))
        self.assertEqual(len({x['chunk_id'] for x in results}), 5)
        self.assertEqual([x['score'] for x in results], sorted([x['score'] for x in results], reverse=True))

    def test_provenance(self):
        for x in self.response['results']:
            source = self.chunks[x['chunk_id']]
            for field in ('document_id', 'title', 'text', 'source', 'file_path', 'character_start', 'character_end', 'chunk_index'):
                self.assertEqual(x[field], source[field])
            self.assertEqual(x['document_types'], source['document_type_candidates'])

    def test_rrf_preserved(self):
        for x in self.response['results']:
            self.assertAlmostEqual(x['rrf_score'], x['semantic_rrf_contribution'] + x['bm25_rrf_contribution'], places=12)
            self.assertEqual(x['rank_change'], x['rrf_rank'] - x['rank'])
            self.assertEqual(x['score'], x['reranker_score'])

    def test_type_filter(self):
        x = self.engine.search('model deployment requirements', top_k=3, document_type='prd')
        self.assertGreater(x['result_count'], 0)
        self.assertTrue(all('prd' in y['document_types'] for y in x['results']))

    def test_document_filter(self):
        doc = self.response['results'][0]['document_id']
        x = self.engine.search('rollback', document_id=doc)
        self.assertGreater(x['result_count'], 0)
        self.assertTrue(all(y['document_id'] == doc for y in x['results']))

    def test_empty_filter(self):
        x = self.engine.search('rollback', document_id='nonexistent-test-document')
        self.assertEqual(x['results'], [])
        self.assertEqual(x['candidate_statistics']['reranked_candidates'], 0)

    def test_threshold_accounting(self):
        x = self.engine.search('rollback', score_threshold=1e6)
        self.assertEqual(x['result_count'], 0)
        self.assertEqual(x['candidate_statistics']['threshold_rejected'], x['candidate_statistics']['reranked_candidates'])

    def test_repeatability(self):
        x = self.engine.search('rollback')
        self.assertEqual([y['chunk_id'] for y in x['results']], [y['chunk_id'] for y in self.response['results']])
        for a, b in zip(x['results'], self.response['results']):
            self.assertTrue(math.isclose(a['score'], b['score'], rel_tol=1e-5, abs_tol=1e-4))

    def test_json(self):
        self.assertEqual(json.loads(json.dumps(self.response, allow_nan=False)), self.response)

    def test_latency(self):
        times = self.response['latency_ms']
        self.assertTrue(all(math.isfinite(v) and v >= 0 for v in times.values()))
        self.assertGreaterEqual(times['total'], times['hybrid_retrieval'] + times['reranking'])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            self.engine.search('rollback', top_k=21)

    def test_retrieval_failure(self):
        with patch.object(self.engine.hybrid_engine, 'search', side_effect=RuntimeError('injected')):
            with self.assertRaises(r.RerankingError):
                self.engine.search('rollback')
        self.assertEqual(self.engine.search('rollback', top_k=1)['result_count'], 1)


class LifecycleTests(unittest.TestCase):
    def test_partial_initialisation(self):
        with patch.object(r, 'HybridSearchEngine') as hybrid, patch.object(r, 'CrossEncoderReranker', side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):
                r.RerankedSearchEngine()
            hybrid.return_value.__exit__.assert_called_once()

    def test_closed_model(self):
        with r.CrossEncoderReranker() as model:
            pass
        model.close()
        with self.assertRaises(RuntimeError):
            model.score('rollback', [])

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            r.RerankedSearchEngine(candidate_depth=41)


if __name__ == '__main__':
    unittest.main(verbosity=2)

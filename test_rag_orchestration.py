"""Isolated orchestration tests; no model downloads or inference."""
import unittest
from dataclasses import replace
from copy import deepcopy
import json
from rag_engine import (RAGEngine, RAGConfig, RAGError, RAGInitialisationError,
                        RAGRetrievalError, RAGGenerationError, EvidenceValidationError)


def evidence():
    text = 'Expense claims must be submitted within 30 days.'
    return dict(rank=1, score=5.0, reranker_score=5.0, chunk_id='chunk-1',
                document_id='doc-1', title='Expense policy', source='confluence',
                file_path='data/raw/doc-1.txt', document_types=['policy'],
                chunk_index=0, character_start=0, character_end=len(text), text=text)


class Resource:
    def __init__(self, name, events):
        self.name, self.events = name, events
    def __enter__(self):
        self.events.append('enter:' + self.name)
        return self
    def __exit__(self, *args):
        self.events.append('exit:' + self.name)
        return False


class Retrieval(Resource):
    def __init__(self, events):
        super().__init__('retrieval', events)
        self.calls = []
        self.response = {'results': [evidence()], 'result_count': 1}
        self.error = None
    def search(self, question, **kwargs):
        self.calls.append((question, kwargs))
        if self.error:
            raise self.error
        return deepcopy(self.response)


class LLM(Resource):
    def __init__(self, events):
        super().__init__('llm', events)
        self.calls = []
        self.error = None
        self.output = {'claims': [{'text': 'Expense claims are due within 30 days.',
                                  'references': ['E1']}], 'insufficient_evidence': False}
    def context_budget(self, prompt, system_prompt, config):
        tokens = len(prompt.split()) + len(system_prompt.split()) + 10
        required = tokens + config.max_new_tokens
        return dict(context_size=self.context_size, prompt_tokens=tokens,
                    reserved_completion_tokens=config.max_new_tokens,
                    required_tokens=required, remaining_tokens=self.context_size-required,
                    fits_context=required <= self.context_size)
    def generate(self, prompt, system_prompt, config, json_schema):
        self.calls.append((prompt, system_prompt, config, json_schema))
        if self.error:
            raise self.error
        return dict(output_format='json_schema', finish_reason='stop',
                    reached_generation_limit=False, structured_output=deepcopy(self.output),
                    usage={'prompt_tokens': self.context_budget(prompt, system_prompt, config)['prompt_tokens']},
                    latency_ms={'generation': 1.0})


class TestRAGOrchestration(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.retrieval = Retrieval(self.events)
        self.llm = LLM(self.events)
        self.retrieval_kwargs = None
        self.llm_kwargs = None
    def retrieval_factory(self, **kwargs):
        self.retrieval_kwargs = kwargs
        return self.retrieval
    def llm_factory(self, **kwargs):
        self.llm_kwargs = kwargs
        self.llm.context_size = kwargs['context_size']
        return self.llm
    def engine(self, config=None):
        engine = RAGEngine(config, retrieval_factory=self.retrieval_factory,
                           llm_factory=self.llm_factory)
        self.addCleanup(engine.close)
        return engine
    def test_default_budget(self):
        self.assertEqual(self.engine().config.generation.max_new_tokens, 256)
    def test_explicit_budget(self):
        self.assertEqual(self.engine(RAGConfig()).config.generation.max_new_tokens, 128)
    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            self.engine({})
        self.assertEqual(self.events, [])
    def test_retrieval_configuration(self):
        self.engine(replace(RAGConfig(), candidate_depth=10, semantic_depth=12, keyword_depth=15, reranker_batch_size=2))
        self.assertEqual(self.retrieval_kwargs, dict(candidate_depth=10, batch_size=2, semantic_depth=12, keyword_depth=15))
    def test_llm_configuration(self):
        self.engine()
        self.assertEqual(self.llm_kwargs, dict(context_size=4096, cpu_threads=8, batch_size=256, gpu_layers=0))
    def test_initialisation_latency(self):
        self.assertGreaterEqual(self.engine().initialisation_ms, 0)
    def test_close_order(self):
        engine = self.engine()
        engine.close()
        self.assertEqual(self.events, ['enter:retrieval','enter:llm','exit:llm','exit:retrieval'])
    def test_close_idempotent(self):
        engine = self.engine()
        engine.close()
        engine.close()
        self.assertEqual(self.events.count('exit:llm'), 1)
    def test_context_manager(self):
        with self.engine() as engine:
            self.assertIsInstance(engine, RAGEngine)
        self.assertEqual(self.events[-2:], ['exit:llm','exit:retrieval'])
    def test_context_exception_propagates(self):
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            with self.engine():
                raise RuntimeError('test failure')
        self.assertEqual(self.events[-2:], ['exit:llm','exit:retrieval'])
    def test_closed_answer(self):
        engine = self.engine()
        engine.close()
        with self.assertRaises(RAGError):
            engine.answer('Question')
    def test_closed_enter(self):
        engine = self.engine()
        engine.close()
        with self.assertRaises(RAGError):
            engine.__enter__()
    def test_llm_initialisation_failure(self):
        def fail(**kwargs):
            raise RuntimeError('model unavailable')
        with self.assertRaises(RAGInitialisationError) as caught:
            RAGEngine(retrieval_factory=self.retrieval_factory, llm_factory=fail)
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertEqual(self.events, ['enter:retrieval','exit:retrieval'])
    def test_retrieval_initialisation_failure(self):
        def fail(**kwargs):
            raise RuntimeError('index unavailable')
        with self.assertRaises(RAGInitialisationError):
            RAGEngine(retrieval_factory=fail, llm_factory=self.llm_factory)
        self.assertEqual(self.events, [])
    def test_interrupt_cleanup(self):
        def fail(**kwargs):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            RAGEngine(retrieval_factory=self.retrieval_factory, llm_factory=fail)
        self.assertEqual(self.events, ['enter:retrieval','exit:retrieval'])
    def test_successful_answer(self):
        result = self.engine().answer('When are expense claims due?')
        self.assertIn('30 days. [E1]', result['answer'])
        self.assertFalse(result['insufficient_evidence'])
        self.assertEqual(result['retrieval_strategy'], 'hybrid_cross_encoder')
    def test_question_trimmed(self):
        result = self.engine().answer('  Question  ')
        self.assertEqual(result['question'], 'Question')
        self.assertEqual(self.retrieval.calls[0][0], 'Question')
    def test_filters_forwarded(self):
        self.engine(replace(RAGConfig(), score_threshold=0.5)).answer('Question', document_type='policy', document_id='doc-1')
        self.assertEqual(self.retrieval.calls[0][1], dict(top_k=20, document_type='policy', document_id='doc-1', score_threshold=0.5))
    def test_invalid_questions(self):
        engine = self.engine()
        for value in (None, 12, '', '  ', '<|im_start|>', 'x'*10001):
            with self.subTest(value=str(value)[:30]), self.assertRaises(ValueError):
                engine.answer(value)
        self.assertEqual(self.retrieval.calls, [])
    def test_invalid_filters(self):
        engine = self.engine()
        for field in ('document_type','document_id'):
            for value in ('', '  ', 1, False):
                with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                    engine.answer('Question', **{field:value})
        self.assertEqual(self.retrieval.calls, [])
    def test_retrieval_error_wrapped(self):
        self.retrieval.error = RuntimeError('index failure')
        with self.assertRaises(RAGRetrievalError) as caught:
            self.engine().answer('Question')
        self.assertIs(caught.exception.__cause__, self.retrieval.error)
        self.assertEqual(self.llm.calls, [])
    def test_retrieval_value_error(self):
        self.retrieval.error = ValueError('invalid query')
        with self.assertRaisesRegex(ValueError, 'invalid query'):
            self.engine().answer('Question')
    def test_malformed_retrieval(self):
        engine = self.engine()
        for response in (None, [], {}, {'results': [], 'result_count': True}, {'results': [], 'result_count': 1}, {'results': {}, 'result_count': 0}, {'results': [evidence()]*21, 'result_count':21}):
            self.retrieval.response = response
            with self.subTest(response_type=type(response)), self.assertRaises(RAGRetrievalError):
                engine.answer('Question')
        self.assertEqual(self.llm.calls, [])
    def test_invalid_evidence(self):
        self.retrieval.response['results'][0]['character_end'] = 1
        with self.assertRaises(EvidenceValidationError):
            self.engine().answer('Question')
        self.assertEqual(self.llm.calls, [])
    def test_no_evidence(self):
        self.retrieval.response = {'results': [], 'result_count': 0}
        result = self.engine().answer('Question')
        self.assertTrue(result['insufficient_evidence'])
        self.assertTrue(result['generation_skipped'])
        self.assertEqual(result['sources'], [])
        self.assertEqual(result['latency_ms']['model_generation'], 0)
        self.assertEqual(self.llm.calls, [])
    def test_generation_error(self):
        self.llm.error = RuntimeError('inference failure')
        with self.assertRaises(RAGGenerationError):
            self.engine().answer('Question')
    def test_invalid_reference(self):
        self.llm.output['claims'][0]['references'] = ['E99']
        with self.assertRaises(RAGGenerationError):
            self.engine().answer('Question')
    def test_source_provenance(self):
        result = self.engine().answer('Question')
        source, = result['sources']
        self.assertEqual(source['evidence_reference'], 'E1')
        for key in ('document_id','chunk_id','title','source','file_path','character_start','character_end'):
            self.assertEqual(source[key], evidence()[key])
        self.assertEqual(source['retrieval_rank'], 1)
    def test_uncited_source_excluded(self):
        other = dict(evidence(), rank=2, score=4.0, reranker_score=4.0, chunk_id='chunk-2', document_id='doc-2', text='Other evidence.', character_end=len('Other evidence.'))
        self.retrieval.response = {'results':[evidence(),other], 'result_count':2}
        result = self.engine().answer('Question')
        self.assertEqual(len(result['context']['selected_evidence']), 2)
        self.assertEqual(len(result['sources']), 1)
    def test_latency_accounting(self):
        latency = self.engine().answer('Question')['latency_ms']
        for key in ('retrieval','context_construction','context_and_generation','model_generation','total'):
            self.assertGreaterEqual(latency[key], 0)
        self.assertGreaterEqual(latency['total'], latency['retrieval'] + latency['context_and_generation'])
        self.assertEqual(latency['model_generation'], 1.0)
    def test_repeated_requests(self):
        engine = self.engine()
        engine.answer('First question')
        engine.answer('Second question')
        self.assertEqual(len(self.retrieval.calls), 2)
        self.assertEqual(len(self.llm.calls), 2)
        self.assertEqual(self.events, ['enter:retrieval','enter:llm'])
    def test_json_serialisable(self):
        result = self.engine().answer('Question')
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == '__main__':
    unittest.main()

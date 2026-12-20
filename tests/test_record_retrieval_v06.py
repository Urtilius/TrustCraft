import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chat
from app.chat_memory import ChatStore
from app.mrg_core import MemoryGate
from app.record_memory import RecordGate, MAX_CONTEXT_CHARS
from app.record_retrieval import RecordRetrieval, embed, normalized
from benchmark import recall_v06


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / 'test.db'
        self.gate = RecordGate(MemoryGate(self.db))
        self.output = []
        self.engine = RecordRetrieval(self.gate, self.output.append)
        self.mock = self.enterContext(patch('app.record_retrieval.embed'))
        self.mock.side_effect = lambda texts: [[1, 0] for _ in texts]

    def save(self, key, value=None, scope='general', kind='fact', **options):
        token, _ = self.gate.propose(kind, key, scope, value, **options)
        self.gate.decide(token, True)

    def test_lexical_default_and_empty_memory(self):
        self.save('дом', 'Казань')
        for q in ['дом?', 'Казань', 'где живу?', '']:
            self.assertEqual(self.engine.context('work', q), self.gate.context('work', q))
        self.engine.configure('hybrid')
        self.save('дом', operation='archive')
        self.assertEqual(self.engine.context('work', 'дом'), [])
        self.mock.assert_not_called()

    def test_paraphrase_and_diagnostic(self):
        self.save('путь', 'Езжу на велосипеде')
        self.engine.configure('hybrid')
        self.engine.command('work', '/recall Как добираюсь до офиса?', False)
        self.assertIn('fact/путь', self.output[-1])
        self.assertIn('cos = 1.000', self.output[-1])
        self.assertNotIn('велосипеде', self.output[-1])

    def test_low_similarity_abstains_and_keeps_keyword(self):
        self.save('город', 'Москва')
        self.engine.configure('hybrid')
        self.mock.side_effect = [[[3, 0], [1, 3]], [[-3, 0]]]
        self.assertEqual(self.engine.context('work', 'задача'), [])
        self.assertEqual(self.engine.context('work', 'город')[0]['value'], 'Москва')

    def test_only_one_semantic_addition_and_priority(self):
        for key in ['бар', 'дом', 'парк']:
            self.save(key, key)
        self.engine.configure('hybrid')
        self.mock.side_effect = [[[1, 0], [3, 1], [1, 0], [0, 1]]]
        result = self.engine.context('work', 'парк')
        self.assertEqual([r['record_key'] for r in result], ['парк', 'дом'])

    def test_scope_and_archive_before_embedding(self):
        self.save('город', 'Москва')
        self.save('город', 'Тула', 'work')
        self.save('город', scope='work', operation='archive')
        self.save('пароль', 'Скрытый текст', 'personal')
        self.save('метро', 'Офис')
        self.engine.configure('hybrid')
        self.engine.context('work', 'как добраться')
        self.mock.assert_called_once_with(['как добраться', 'метро — Офис'])

    def test_version_cache_and_status(self):
        self.save('задача', 'Купить билет', kind='plan', due='2000-01-01')
        self.engine.configure('hybrid')
        self.assertTrue(self.engine.context('work', 'вопрос')[0]['overdue'])
        self.engine.context('work', 'другой')
        self.mock.assert_called_with(['другой'])
        self.save('задача', kind='plan', operation='status', status='done')
        record = self.engine.context('work', 'вопрос')[0]
        self.assertEqual((record['status'], record['version'], record['overdue']), ('done', 2, False))
        self.assertEqual(len(self.mock.call_args.args[0]), 2)
        self.assertEqual(len(self.engine.cache), 1)

    def test_concurrent_replacement(self):
        self.save('дом', 'Москва')
        def change(texts):
            self.save('дом', 'Тула')
            return [[1], [1]]
        self.mock.side_effect = change
        self.engine.configure('hybrid')
        self.assertEqual(self.engine.context('work', 'дом')[0]['value'], 'Тула')
        self.assertFalse(self.engine.cache)

    def test_budget(self):
        for key in ['дом', 'парк', 'улица', 'почта']:
            self.save(key, '"' * 400)
        self.engine.configure('hybrid')
        records = self.engine.context('general', 'дом парк улица почта')
        self.assertTrue(0 < len(records) <= 3)
        self.assertLessEqual(len(json.dumps(records, ensure_ascii=False)), MAX_CONTEXT_CHARS)

    def test_failure_falls_back_once_and_retry_is_explicit(self):
        self.save('дом', 'Москва')
        self.engine.configure('hybrid')
        self.mock.side_effect = [TimeoutError('sensitive'), [[1], [1, 0]]]
        for _ in range(2):
            self.assertEqual(self.engine.context('work', 'дом'), self.gate.context('work', 'дом'))
        self.assertEqual(self.mock.call_count, 1)
        self.assertNotIn('sensitive', str(self.output))
        self.engine.command('work', '/retrieval hybrid', False)
        self.engine.context('work', 'дом')
        self.assertEqual(self.engine.mode, 'lexical')
        self.assertEqual(self.mock.call_count, 2)

    def test_invalid_vectors(self):
        for batch in ([], None, ['oops'], [[]], [[True]], [[float('inf')]], [[float('nan')]], [[0]]):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                normalized(batch, 1)

    def test_cli_private_search_and_history(self):
        self.save('дом', 'Москва')
        commands = ['/retrieval hybrid', '/recall Где живу?', '/search public', '/private',
                    '/retrieval hybrid', '/recall дом', 'дом', '/normal', 'где живу?', '/exit']
        with (patch.object(chat, 'DB', self.db), patch.object(chat, 'run_search'),
              patch.object(chat, 'maybe_suggest_preferences'),
              patch.object(chat, 'chat', return_value='ok') as model,
              patch('sys.argv', ['chat.py']), patch('builtins.input', side_effect=commands),
              redirect_stdout(io.StringIO())):
            chat.main()
        self.mock.assert_called_once_with(['Где живу?', 'дом — Москва'])
        self.assertEqual(model.call_count, 2)
        self.assertNotIn('Москва', str(model.call_args_list))
        self.assertEqual(sum(r['message_count'] for r in ChatStore(self.db).sessions()), 2)

    def test_chat_gets_confirmed_record_without_diagnostic_scores(self):
        self.save('дом', 'Москва')
        with (patch.object(chat, 'DB', self.db), patch.object(chat, 'maybe_suggest_preferences'),
              patch.object(chat, 'chat', return_value='ok') as model,
              patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=['/retrieval hybrid', 'где живу?', '/exit']),
              redirect_stdout(io.StringIO())):
            chat.main()
        messages = model.call_args.args[0]
        self.assertIn('Москва', str(messages))
        self.assertNotIn('cos =', str(messages))
        self.assertEqual(messages[-1]['content'], 'где живу?')

    def test_over_limit_never_sends_partial_subset(self):
        self.save('дом', 'Москва')
        self.save('транспорт', 'Метро')
        self.engine.configure('hybrid')
        with patch('app.record_retrieval.MAX_ROWS', 1):
            result = self.engine.context('work', 'транспорт')
        self.assertEqual(result[0]['value'], 'Метро')
        self.mock.assert_not_called()

    def test_benchmark_will_not_report_fallback_as_hybrid(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(recall_v06.main(), 0)
            self.mock.side_effect = ConnectionError()
            self.assertEqual(recall_v06.main(), 1)
        self.assertEqual(out.getvalue().count('hybrid Hit@1'), 1)


class TransportTests(unittest.TestCase):
    @patch('app.record_retrieval.HTTPConnection')
    def test_local_batch_closed(self, client):
        conn = client.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"embeddings":[[1],[2]]}'
        self.assertEqual(embed(['вопрос', 'запись']), [[1], [2]])
        client.assert_called_once_with('127.0.0.1', 11434, timeout=30)
        method, path, body, _ = conn.request.call_args.args
        self.assertEqual((method, path), ('POST', '/api/embed'))
        self.assertEqual(json.loads(body), {'input': ['вопрос', 'запись'],
                                            'model': 'bge-m3:latest', 'truncate': False})
        conn.close.assert_called_once()

    @patch('app.record_retrieval.HTTPConnection')
    def test_no_redirect(self, client):
        conn = client.return_value
        conn.getresponse.return_value.status = 307
        with self.assertRaises(ValueError):
            embed(['данные'])
        conn.request.assert_called_once()
        conn.close.assert_called_once()

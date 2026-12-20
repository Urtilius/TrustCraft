"""Offline checks for guarded retrieval. All records and model outputs are synthetic."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chat
from app import record_intent as intent
from app.mrg_core import MemoryGate
from app.record_memory import RecordGate
from app.record_retrieval import RecordRetrieval


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.http = self.enterContext(patch.object(intent, 'HTTPConnection'))
        self.conn = self.http.return_value
        self.res = self.conn.getresponse.return_value
        self.res.status = 200

    def send(self, value, **extra):
        obj = {'done': True, 'done_reason': 'stop',
               'message': {'role': 'assistant', 'content': value}}
        obj.update(extra)
        self.res.read.return_value = json.dumps(obj).encode()
        return intent.classify('Что я планирую?')

    def test_only_question_and_instruction(self):
        self.assertEqual(self.send(' P\n'), 'P')
        self.http.assert_called_once_with('127.0.0.1', 11434, timeout=30)
        method, path, body, _ = self.conn.request.call_args.args
        self.assertEqual((method, path), ('POST', '/api/chat'))
        data = json.loads(body)
        self.assertEqual(data['messages'], [
            {'role': 'system', 'content': intent.PROMPT},
            {'role': 'user', 'content': 'Что я планирую?'}])
        self.assertFalse(data['think'])
        self.assertEqual(data['options']['temperature'], 0)
        self.conn.close.assert_called_once()

    def test_invalid_or_partial(self):
        for text in ('', 'P extra', 'Да', 'P G', None, ['P']):
            self.assertEqual(self.send(text), intent.INVALID)
        for override in ({'done': False}, {'error': 'bad'}, {'done_reason': 'length'},
                         {'message': {'role': 'user', 'content': 'P'}}):
            self.assertEqual(self.send('P', **override), intent.INVALID)
        self.res.read.return_value = b'bad json'
        self.assertEqual(intent.classify('x'), intent.INVALID)

    def test_http_failure(self):
        self.res.status = 307
        self.assertEqual(self.send('P'), intent.INVALID)
        self.conn.request.assert_called_once()
        self.conn.request.side_effect = TimeoutError()
        self.assertEqual(intent.classify('x'), intent.INVALID)
        self.assertEqual(self.conn.close.call_count, 2)


class GuardedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/'offline.db'
        self.gate = RecordGate(MemoryGate(self.db))
        self.save('музей', 'На выставку в субботу')
        self.ask = Mock(return_value=False)
        self.output = []
        self.engine = RecordRetrieval(self.gate, self.output.append, self.ask)
        self.engine.configure('guarded')
        self.classify = self.enterContext(patch('app.record_retrieval.classify', return_value='P'))
        self.embed = self.enterContext(patch('app.record_retrieval.embed'))
        self.embed.side_effect = lambda texts: [[1, 0] for _ in texts]

    def save(self, key, value):
        token, _ = self.gate.propose('plan', key, 'general', value)
        self.gate.decide(token, True)

    def test_general_and_invalid_skip_even_exact_key(self):
        with patch.object(self.gate, 'candidates') as read:
            for label in ('G', 'INVALID', 'P and more'):
                self.classify.return_value = label
                self.assertEqual(self.engine.context('general', 'музей'), [])
            read.assert_not_called()
        self.embed.assert_not_called()
        self.ask.assert_not_called()
        self.assertEqual(self.engine.mode, 'guarded')

    def test_uncertain_permission_is_one_shot(self):
        self.classify.return_value = 'U'
        self.ask.side_effect = [True, False, 'ДА']
        self.assertEqual(len(self.engine.context('work', 'музей')), 1)
        for _ in range(2):
            self.assertEqual(self.engine.context('work', 'музей'), [])
        self.assertEqual(self.ask.call_count, 3)
        self.embed.assert_called_once()
        self.assertIsNone(self.engine.best)
        self.assertEqual(self.engine.reasons, {})

    def test_no_confirmation_handler(self):
        self.classify.return_value = 'U'
        engine = RecordRetrieval(self.gate)
        engine.configure('guarded')
        self.assertEqual(engine.context('general', 'музей'), [])
        self.embed.assert_not_called()

    def test_only_first_record(self):
        self.save('подарок', 'На день рождения')
        rows = self.engine.context('work', 'музей в какой день?')
        self.assertEqual([r['record_key'] for r in rows], ['музей'])
        self.assertEqual(len(self.engine.reasons), 1)

    def test_semantic_threshold_and_existing_hybrid(self):
        # cosine = 3/sqrt(34), between 0.50 and 0.55
        self.embed.side_effect = lambda texts: [[1, 0], [3, 5]]
        self.assertEqual(len(self.engine.context('work', 'Поход?')), 1)
        self.engine.configure('hybrid')
        self.assertEqual(self.engine.context('work', 'Поход?'), [])
        self.engine.configure('lexical')
        self.assertEqual(len(self.engine.context('work', 'музей')), 1)
        self.classify.assert_called_once()

    def test_embedding_error_does_not_disable_gate(self):
        self.embed.side_effect = TimeoutError()
        self.assertEqual(self.engine.context('general', 'музей'), [])
        self.assertEqual(self.engine.mode, 'guarded')
        self.classify.return_value = 'G'
        self.assertEqual(self.engine.context('general', 'музей'), [])
        self.assertEqual(self.classify.call_count, 2)
        self.embed.assert_called_once()

    def test_concurrent_change(self):
        def replace(texts):
            self.save('музей', 'В другое время')
            return [[1], [1]]
        self.embed.side_effect = replace
        self.assertEqual(self.engine.context('general', 'музей'), [])
        self.assertEqual(self.engine.cache, {})

    def test_limit_no_lexical_fallback(self):
        with patch('app.record_retrieval.MAX_ROWS', 0):
            self.assertEqual(self.engine.context('general', 'музей'), [])
        self.embed.assert_not_called()

    def test_cli_private_and_web_bypass_and_resume_guarded(self):
        commands = ['/retrieval guarded', '/search public', '/private', '/recall музей',
                    'private', '/normal', 'музей', '/exit']
        self.classify.return_value = 'G'
        with (patch.object(chat, 'DB', self.db), patch.object(chat, 'run_search') as web,
              patch.object(chat, 'chat', return_value='ok') as model,
              patch.object(chat, 'maybe_suggest_preferences'), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=commands), redirect_stdout(io.StringIO())):
            chat.main()
        web.assert_called_once()
        self.classify.assert_called_once_with('музей')
        self.embed.assert_not_called()
        self.assertEqual(model.call_count, 2)
        self.assertNotIn('На выставку', str(model.call_args_list))

    def test_cli_confirmation_strict(self):
        with (patch('builtins.input', side_effect=['ДА', 'да', '', EOFError(), KeyboardInterrupt()]),
              redirect_stdout(io.StringIO())):
            self.assertTrue(chat.confirm_lookup())
            for _ in range(4):
                self.assertFalse(chat.confirm_lookup())

    def test_preview_has_no_auto_grant(self):
        self.classify.return_value = 'G'
        self.engine.command('general', '/recall музей', False)
        self.assertTrue(any(x.startswith('G ') for x in self.output))
        self.embed.assert_not_called()

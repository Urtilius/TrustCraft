"""Plan status must come from the current effective record, even on a weak vector match."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chat
from app.chat_memory import ChatStore
from app.mrg_core import MemoryGate
from app.plan_lookup import show, status_reply
from app.record_memory import RecordGate
from app.record_retrieval import RecordRetrieval

SHORT = 'Какой статус у моей курсовой?'
FULL = 'Что я планировал сделать для курсовой работы и выполнил ли я это?'


class PlanLookupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/'offline.db'
        self.gate = RecordGate(MemoryGate(self.db))
        self.save(value='Подготовить эксперимент MRG', due='2027-01-20')
        self.save(operation='status', status='done')
        self.output = []
        self.engine = RecordRetrieval(self.gate, self.output.append)
        self.engine.configure('guarded')
        self.classify = self.enterContext(patch('app.record_retrieval.classify', return_value='P'))
        self.embed = self.enterContext(patch('app.record_retrieval.embed',
                                           side_effect=AssertionError('unexpected vector lookup')))

    def save(self, key='курсовая', scope='general', **kwargs):
        token, _ = self.gate.propose('plan', key, scope, **kwargs)
        self.gate.decide(token, True)

    def run_cli(self, *commands):
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=[*commands, '/exit']),
              patch.object(chat, 'chat', side_effect=AssertionError('unexpected generated answer')),
              patch.object(chat, 'maybe_suggest_preferences') as suggest,
              redirect_stdout(io.StringIO()) as text):
            chat.main()
        suggest.assert_not_called()
        return text.getvalue()

    def test_preview_and_new_chat_match(self):
        out = self.run_cli('/retrieval guarded', '/recall ' + SHORT, '/new', FULL)
        self.assertIn('plan/курсовая [general v2]', out)
        self.assertIn('статус = done', out)
        self.assertIn('Подготовить эксперимент MRG', out)
        self.assertIn('отмечен как выполненный (done)', out)
        self.assertEqual(self.classify.call_count, 2)
        self.assertEqual(sum(r['message_count'] for r in ChatStore(self.db).sessions()), 2)

    def test_exact_command_is_read_only_without_ollama(self):
        old = self.gate.history('plan','курсовая','general')
        out = self.run_cli('/retrieval guarded', '/plan-show курсовая', '/plan-show курсовая done')
        self.assertIn('2027-01-20', out)
        self.assertIn('Формат: /plan-show', out)
        self.assertEqual(old, self.gate.history('plan','курсовая','general'))
        self.assertFalse(any(r['message_count'] for r in ChatStore(self.db).sessions()))
        self.classify.assert_not_called()

    def test_effective_scope_and_archive(self):
        self.assertIn('(done)', show(self.gate, 'work', 'курсовая'))
        self.save(scope='work', value='Рабочая версия', due='2000-01-01')
        self.assertIn('(planned)', status_reply(self.engine, 'work', SHORT, False))
        self.save(scope='work', operation='status', status='cancelled')
        self.assertIn('(cancelled)', show(self.gate, 'work', 'курсовая'))
        self.save(scope='work', operation='archive')
        self.assertEqual(self.engine.context('work', SHORT), [])
        self.assertNotIn('MRG', show(self.gate, 'work', 'курсовая'))

    def test_ambiguous_never_guesses(self):
        self.save('курсовой', value='Второй проект')
        self.assertEqual(self.engine.context('general', SHORT), [])
        self.assertIn('Второй проект', show(self.gate, 'general', 'курсовой'))
        self.assertIn('MRG', show(self.gate, 'general', 'курсовая'))

    def test_no_unrelated_substitution(self):
        self.save('проект', value='Статус дипломной работы')
        self.assertIn('/plan-show', status_reply(self.engine, 'work', 'Какой статус у моей дипломной?', False))
        self.assertIsNone(status_reply(self.engine, 'work', 'Что такое статус проекта?', False))

    def test_other_keys_and_forms(self):
        self.save('контрольная', value='Проверить расчёты')
        self.assertIn('Проверить расчёты', status_reply(self.engine, 'general', 'Выполнила ли я контрольную?', False))
        self.save('code_review', value='Review')
        self.assertIn('Review', status_reply(self.engine, 'general', 'Каков статус плана «code_review»?', False))

    def test_denial_and_errors_skip_read(self):
        with patch.object(self.gate, 'candidates') as read:
            for label in ('G', 'U', 'INVALID'):
                self.classify.return_value = label
                self.assertIn('/plan-show', status_reply(self.engine, 'general', FULL, False))
            read.assert_not_called()

    def test_private_and_restore_guard(self):
        with patch.object(RecordGate, 'candidates') as read:
            out = self.run_cli('/retrieval guarded', '/private', '/plan-show курсовая',
                               '/recall ' + SHORT, FULL, '/normal', '/retrieval')
            read.assert_not_called()
        self.assertNotIn('Подготовить эксперимент', out)
        self.assertEqual(out.count('Режим подбора записей: guarded'), 2)
        self.classify.assert_not_called()

    def test_latest_state_beats_history(self):
        before = status_reply(self.engine, 'general', FULL, False)
        self.save(operation='status', status='planned')
        after = status_reply(self.engine, 'general', FULL, False)
        self.assertIn('(done)', before)
        self.assertIn('(planned)', after)
        self.assertNotIn('(done)', after)

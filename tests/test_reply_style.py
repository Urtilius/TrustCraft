"""No Ollama or user data required."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import chat
from app.chat_memory import ChatStore, Conversation
from app.mrg_core import ALLOWED_VALUES, MemoryGate
from app.ollama_client import LIMIT_NOTICE, chat as ollama_chat
from benchmark import reply_style as probe


class ReplyStyleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / 'synthetic.db'
        self.gate = MemoryGate(db)
        self.store = ChatStore(db)
        self.dialog = Conversation(self.store)

    def test_all_supported_values_have_instructions_and_a_probe(self):
        self.assertEqual({k: set(v) for k, v in chat.STYLE_PROMPTS.items()}, ALLOWED_VALUES)
        self.assertEqual({k: {a, b} for k, a, b, _ in probe.PAIRS}, ALLOWED_VALUES)

    def test_compact_example_and_scoped_exception(self):
        probe.approve(self.gate, 'response_length', 'short')
        probe.approve(self.gate, 'examples', 'on')
        pid, _ = self.gate.propose('examples', 'off', 'work')
        self.gate.decide(pid, True)
        question = 'Что такое переменная?'
        with patch.object(chat, 'chat', return_value='Ответ') as model:
            messages, _ = chat.model_reply(self.gate, self.dialog, 'general', question)
            model.assert_called_once_with(messages, max_tokens=256)
        self.assertIn('включая пример', messages[1]['content'])
        self.assertIn('один конкретный пример', messages[1]['content'])
        work = chat.build_messages(self.gate, Conversation(self.store, scope='work'), 'work', question)
        self.assertIn('без примеров', work[1]['content'])
        self.assertNotIn('один конкретный пример', work[1]['content'])

    def test_brief_request_is_temporary(self):
        probe.approve(self.gate, 'response_length', 'detailed')
        before = self.gate.history()
        first = chat.build_messages(self.gate, self.dialog, 'general', 'Объясни кратко, что такое массив.')
        second = chat.build_messages(self.gate, self.dialog, 'general', 'Зачем нужны массивы?')
        self.assertNotIn('подробные', first[1]['content'])
        self.assertIn('подробные', second[1]['content'])
        self.assertEqual(before, self.gate.history())

    def test_memory_guidance_only_when_records_selected(self):
        probe.approve(self.gate, 'examples', 'on')
        text = 'Как называется мой проект?'
        found = chat.build_messages(self.gate, self.dialog, 'general', text, probe.SyntheticFact())
        self.assertIn('без примеров, советов', found[1]['content'])
        self.assertNotIn('Маяк', found[1]['content'])
        self.assertIn('Маяк', found[2]['content'])
        for private in (False, True):
            lookup = Mock()
            lookup.context.return_value = []
            result = chat.build_messages(self.gate, Conversation(self.store, private=private),
                                         'general', text, lookup)
            self.assertNotIn('без примеров, советов', result[1]['content'])
            if private:
                lookup.context.assert_not_called()

    def test_observable_signs_and_manual_checks(self):
        for key, a, b in [('response_language', 'Лес', 'Forest'),
                          ('response_length', 'Кратко', 'Сразу несколько слов'),
                          ('examples', 'Основная мысль.', 'Например, число.'),
                          ('answer_format', 'Раз и два', '- Раз\n- Два'),
                          ('address', 'Ты сможешь', 'Вы сможете')]:
            self.assertTrue(probe.check_pair(key, a, b)[0])
            self.assertFalse(probe.check_pair(key, b, a)[0])
        self.assertFalse(probe.check_pair('address', 'ты и вы', 'вы')[0])
        self.assertIsNone(probe.check_pair('tone', 'а', 'б')[0])
        self.assertIsNone(probe.check_pair('explanation_level', 'а', 'б')[0])

    def test_default_budget_cannot_silently_truncate(self):
        with patch('app.ollama_client.urlopen') as http:
            response = http.return_value.__enter__.return_value
            response.read.return_value = b'{"done_reason":"length","message":{"content":"Incomplete"}}'
            answer = ollama_chat([])
            self.assertTrue(answer.endswith(LIMIT_NOTICE))
            self.assertFalse(probe.check_pair('response_length', 'Short', answer)[0])
            self.assertIsNone(probe.check_pair('tone', 'Short', answer)[0])
            with self.assertRaises(RuntimeError):
                ollama_chat([], response_schema={'type': 'object'})
            response.read.return_value = b'{"done_reason":"stop","message":{"content":"Done"}}'
            self.assertEqual(ollama_chat([]), 'Done')

    def test_pronoun_must_be_explicit_in_probe(self):
        self.assertFalse(probe.check_pair('address', 'Можешь начать.', 'Вы можете начать.')[0])
        self.assertTrue(probe.check_pair('address', 'Ты можешь начать.', 'Вы можете начать.')[0])

    def test_tone_pair_keeps_address_fixed(self):
        with patch.object(chat, 'chat', return_value='Ответ') as model, redirect_stdout(io.StringIO()):
            probe.run()
        tone = [c.args[0][1]['content'] for c in model.call_args_list
                if c.args[0][-1]['content'].startswith('Я волнуюсь')]
        self.assertEqual(len(tone), 2)
        self.assertTrue(all('Обращайся на «вы»' in prompt for prompt in tone))
        self.assertNotEqual(tone[0], tone[1])

    def test_probe_uses_empty_history_and_separate_database(self):
        with patch.object(chat, 'DB', self.gate.db_path), patch.object(chat, 'chat', return_value='Ответ') as model, \
                redirect_stdout(io.StringIO()):
            probe.run()
        self.assertEqual(model.call_count, 15)
        self.assertFalse(self.gate.history())
        self.assertFalse(self.dialog.history())
        for i in range(0, 14, 2):
            a, b = [call.args[0] for call in model.call_args_list[i:i+2]]
            self.assertEqual([m['role'] for m in a], ['system', 'system', 'user'])
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[2:], b[2:])
            self.assertNotEqual(a[1], b[1])
        self.assertIn('Маяк', str(model.call_args))

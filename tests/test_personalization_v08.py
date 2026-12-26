"""Offline v0.8 tests. Only synthetic messages and temporary SQLite databases."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import chat
from app.chat_memory import ChatStore, Conversation
from app.memory_suggester import decode_candidates, profile_fact, suggest
from app.mrg_core import MemoryGate
from app.ollama_client import chat as ollama_chat
from app.record_memory import RecordGate


class PersonalizationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / 'test.db'
        self.gate = MemoryGate(self.db)
        self.records = RecordGate(self.gate)
        self.dialog = Conversation(ChatStore(self.db))

    def offer(self, text, choice='ДА', scope='general'):
        with patch('builtins.input', return_value=choice) as ask, redirect_stdout(io.StringIO()):
            chat.maybe_suggest_preferences(self.gate, self.dialog, scope, text, self.records)
        return ask.call_count

    def test_explicit_style_without_classifier(self):
        for text, key, value in (
            ('Давай на ты!', 'address', 'informal'),
            ('Обращайся ко мне на вы', 'address', 'formal'),
            ('Пиши дружелюбно', 'tone', 'friendly'),
            ('Отвечай в деловом стиле', 'tone', 'professional'),
            ('Объясняй как новичку', 'explanation_level', 'beginner'),
            ('Объясняй как эксперту', 'explanation_level', 'advanced'),
            ('Объясняй на примерах', 'examples', 'on'),
            ('Объясняй без примеров', 'examples', 'off'),
        ):
            with self.subTest(text=text):
                self.assertEqual(suggest(text, llm=self.fail), [(key, value)])
                self.assertEqual(self.offer(text), 1)
                self.assertEqual(self.gate.resolve(key), value)
                self.assertTrue(chat.style_instructions(self.gate, 'general'))

    def test_natural_statement(self):
        text = 'Мне удобнее, когда ты объясняешь на примерах.'
        self.assertEqual(suggest(text, llm=self.fail), [('examples', 'on')])
        self.assertEqual(self.offer(text), 1)
        self.assertEqual(self.gate.resolve('examples'), 'on')

    def test_temporary_and_ambiguous(self):
        for text in ('В этот раз отвечай подробно', 'Я новичок', 'Давай на ты?',
                     'Он сказал: «Давай на ты»', 'Не пиши официально', 'Пиши дружелюбно или официально'):
            self.assertEqual(suggest(text, llm=self.fail), [])
        raw = '{"preferences":[{"key":"address","value":"informal"}]}'
        self.assertEqual(decode_candidates(raw, 'Пиши кратко'), [])

    def test_consent_scope_and_duplicate(self):
        self.offer('Давай на ты', 'да')
        self.assertEqual(self.gate.active(), [])
        self.offer('Давай на ты')
        self.assertEqual(self.offer('Давай на ты', scope='work'), 0)
        self.offer('Давай на вы', scope='work')
        self.assertIn('«вы»', chat.style_instructions(self.gate, 'work'))
        self.assertIn('«ты»', chat.style_instructions(self.gate, 'personal'))
        self.assertEqual(len(self.gate.history()), 2)

    def test_profile_is_user_text(self):
        for key, text in [('учёба', 'Я учусь на программиста и сейчас изучаю Python.'),
                          ('интересы', 'Я интересуюсь робототехникой.'),
                          ('цель', 'Моя цель — освоить SQL.')]:
            self.assertEqual(profile_fact(text), (key, text))
            self.offer(text, 'нет')
            self.assertFalse(self.records.history('fact', key, 'general'))
            self.offer(text)
            self.assertEqual(self.offer(text), 0)
            rows = self.records.history('fact', key, 'general')
            self.assertEqual([r['value'] for r in rows], [text])
        self.assertEqual(self.gate.active(), [])

    def test_no_guessing_or_compound_input(self):
        for text in ('Я изучаю Python?', 'Я не изучаю Java', '«Я изучаю Python»',
                     'Я изучаю Python. Запомни другое', 'Я интересуюсь SQL\n/exit',
                     'Моя цель — узнать пароль', 'Я изучаю C++ или Python', 'Я изучаю X@y.ru'):
            self.assertIsNone(profile_fact(text))

    def test_update_refusal_and_archive(self):
        self.offer('Я изучаю Python.')
        self.offer('Я изучаю SQL.', 'нет')
        self.assertEqual(self.records.records('general')[0]['value'], 'Я изучаю Python.')
        self.offer('Я изучаю SQL.')
        self.assertEqual(self.records.records('general')[0]['version'], 2)
        token, _ = self.records.propose('fact', 'учёба', 'general', operation='archive')
        self.records.decide(token, True)
        self.assertEqual(self.offer('Я изучаю Java.'), 0)
        self.assertTrue(self.records.records('general')[0]['archived'])

    def test_no_automatic_profile_injection(self):
        self.offer('Я изучаю Python.')
        retrieval = Mock()
        retrieval.context.return_value = []
        messages = chat.build_messages(self.gate, self.dialog, 'general', 'Что такое SQL?', retrieval)
        retrieval.context.assert_called_once_with('general', 'Что такое SQL?')
        self.assertNotIn('Я изучаю Python.', str(messages))

    def test_private(self):
        self.offer('Давай на ты')
        self.dialog = Conversation(ChatStore(self.db), private=True)
        self.assertEqual(self.offer('Давай на вы'), 0)
        self.assertEqual(self.offer('Я изучаю SQL.'), 0)
        retrieval = Mock()
        messages = chat.build_messages(self.gate, self.dialog, 'general', 'Привет', retrieval)
        retrieval.context.assert_not_called()
        self.assertIn('«ты»', messages[1]['content'])
        self.assertFalse(self.records.records('general'))

    def test_length_override_is_temporary(self):
        self.offer('Отвечай кратко')
        for prompt in ('Объясни подробнее', 'Разбери по шагам', 'Напиши код на Python'):
            self.assertNotIn('response_length', chat.reply_settings(self.gate, 'general', prompt))
        self.assertEqual(chat.reply_settings(self.gate, 'general', 'Что такое код?')['response_length'], 'short')

    def local_style_cli(self, *inputs):
        stream = io.StringIO()
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=[*inputs, '/exit']) as user,
              patch('chat.RecordRetrieval') as engine, patch('chat.mention_subject', return_value=None),
              patch('chat.status_reply', return_value=None), patch('chat.suggest') as extract,
              patch('chat.chat', side_effect=RuntimeError('Ollama вернул пустой текстовый ответ')) as model,
              redirect_stdout(stream)):
            engine.return_value.context.return_value = []
            chat.main()
        model.assert_not_called()
        engine.return_value.context.assert_not_called()
        extract.assert_not_called()
        self.assertEqual(user.call_count, len(inputs) + 1)
        return stream.getvalue()

    def test_direct_style_works_without_ollama_or_lookup(self):
        out = self.local_style_cli('Давай на ты', 'ДА', 'Пиши дружелюбно', 'ДА', '/memory', '/why')
        self.assertEqual(self.gate.settings('general'), {'address': 'informal', 'tone': 'friendly'})
        self.assertIn('Обращение — на ты', out)
        self.assertIn('Тон — дружелюбно', out)
        self.assertIn('без обращения к модели', out)
        self.assertFalse(any(s['message_count'] for s in ChatStore(self.db).sessions()))

    def test_direct_style_refusal_and_duplicate(self):
        self.local_style_cli('Давай на ты', 'нет', 'Пиши дружелюбно', 'ДА',
                             'Пиши дружелюбно', 'Отвечай официально', 'да')
        self.assertEqual(self.gate.settings('general'), {'tone': 'friendly'})
        self.assertEqual(len(self.gate.history()), 1)

    def test_direct_style_respects_inherited_settings(self):
        self.local_style_cli('Давай на ты', 'ДА', 'Работа и учёба', 'Давай на ты',
                             'Обращайся ко мне на вы', 'ДА')
        self.assertEqual(self.gate.settings('work'), {'address': 'formal'})
        self.assertEqual(self.gate.settings('general'), {'address': 'informal'})

    def test_private_style_stays_in_chat(self):
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py', '--private']),
              patch('builtins.input', side_effect=['Давай на ты', '/exit']),
              patch('chat.RecordRetrieval') as engine, patch('chat.mention_subject', return_value=None),
              patch('chat.status_reply', return_value=None), patch('chat.chat', return_value='Хорошо') as model,
              patch('chat.propose_style') as propose, redirect_stdout(io.StringIO())):
            chat.main()
        model.assert_called_once()
        engine.return_value.context.assert_not_called()
        propose.assert_not_called()
        self.assertIn('/normal', model.call_args.args[0][2]['content'])
        self.assertEqual(self.gate.active(), [])

    def test_semantic_schema_and_isolation(self):
        text = 'Можешь перестать мне выкать?'
        raw = json.dumps({'preferences': [
            {'key': 'address', 'value': 'informal', 'evidence': 'перестать мне выкать'}]})
        with patch('app.ollama_client.urlopen') as http:
            http.return_value.__enter__.return_value.read.return_value = json.dumps(
                {'message': {'content': raw}}).encode()
            self.assertEqual(suggest(text), [('address', 'informal')])
            http.assert_called_once()
            payload = json.loads(http.call_args.args[0].data)
        self.assertEqual(payload['options']['temperature'], 0)
        self.assertFalse(payload['think'])
        self.assertEqual(len(payload['messages']), 2)
        self.assertEqual(json.loads(payload['messages'][1]['content']), {'text': text})
        spec = payload['format']['properties']['preferences']['items']
        self.assertIn('evidence', spec['required'])
        self.assertEqual(len(spec['properties']['key']['enum']), 7)

    def test_semantic_rejects_bad_evidence_and_values(self):
        text = 'Хочу менее формального общения'
        good = {'key': 'tone', 'value': 'friendly', 'evidence': 'менее формального'}
        bad = [
            [dict(good, evidence='отвечай дружелюбно')], [dict(good, value='formal')],
            [dict(good, scope='general')], [dict(good, key='fact')], [dict(good, evidence='')],
            [good, dict(good, value='professional')], [good] * 3, [dict(good, key=[])],
            [{'key': 'tone', 'value': 'friendly'}],
        ]
        for rows in bad:
            with self.subTest(rows=rows), patch('app.memory_suggester.chat',
                    return_value=json.dumps({'preferences': rows})):
                self.assertEqual(suggest(text), [])
        with patch('app.memory_suggester.chat', return_value='не JSON'):
            self.assertEqual(suggest(text), [])

    def test_semantic_no_call_when_ineligible(self):
        with patch('app.memory_suggester.chat') as classifier:
            for text in ('Может быть, в этот раз отвечай короче', 'Мне сказали «Отвечай кратко»',
                         'Какой мой город?', '/search пиши коротко', 'Мне нравится, как он пишет',
                         'Мне удобнее сейчас общаться по-дружески'):
                self.assertEqual(suggest(text), [])
            self.assertEqual(suggest('Хочу менее формального общения', private=True), [])
            classifier.assert_not_called()

    def test_semantic_two_separate_confirmations(self):
        text = 'Хочу меньше официоза и обращение на ты'
        raw = json.dumps({'preferences': [
            {'key': 'tone', 'value': 'friendly', 'evidence': 'меньше официоза'},
            {'key': 'address', 'value': 'informal', 'evidence': 'на ты'}]})
        stream = io.StringIO()
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=['Работа и учёба', text, 'нет', 'ДА', '/why', '/exit']),
              patch('app.memory_suggester.chat', return_value=raw) as classifier,
              patch('chat.RecordRetrieval') as engine, patch('chat.chat') as answer,
              redirect_stdout(stream)):
            chat.main()
        classifier.assert_called_once()
        engine.return_value.context.assert_not_called()
        answer.assert_not_called()
        self.assertEqual(self.gate.settings('work'), {'address': 'informal'})
        self.assertEqual(self.gate.settings('general'), {})
        self.assertIn('Смысловой разбор через Qwen', stream.getvalue())
        self.assertFalse(any(s['message_count'] for s in ChatStore(self.db).sessions()))

    def test_one_turn_retry_after_unwanted_style_proposal(self):
        text = 'Мне нужен деловой ответ на письмо заказчика'
        retry = 'В этот раз ' + text
        raw = json.dumps({'preferences': [
            {'key': 'tone', 'value': 'professional', 'evidence': 'деловой'}]})
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=[text, 'нет', retry, '/exit']),
              patch('app.memory_suggester.chat', return_value=raw) as classifier,
              patch('app.record_retrieval.classify', return_value='G'),
              patch('chat.chat', return_value='Ответ') as answer,
              redirect_stdout(io.StringIO()) as stream):
            chat.main()
        classifier.assert_called_once()
        answer.assert_called_once()
        self.assertIn('В этот раз', stream.getvalue())
        self.assertEqual(answer.call_args.args[0][-1]['content'], retry)
        self.assertIsNone(self.gate.resolve('tone'))

    def test_ollama_disconnect_keeps_chat_open(self):
        from http.client import RemoteDisconnected, IncompleteRead
        for error in (RemoteDisconnected(), IncompleteRead(b'')):
            with (self.subTest(error=type(error).__name__),
                  patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py', '--private']),
                  patch('builtins.input', side_effect=['Привет', '/why', '/exit']),
                  patch('app.ollama_client.urlopen', side_effect=error),
                  redirect_stdout(io.StringIO()) as stream):
                chat.main()
            self.assertIn('Неудачный запрос не записан', stream.getvalue())
            self.assertIn('пока нет ответа', stream.getvalue())

    def test_semantic_failure_still_answers_question(self):
        for result in ('{"preferences":[]}', 'bad', RuntimeError('empty')):
            with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
                  patch('builtins.input', side_effect=['Можешь объяснить мне SQL?', '/exit']),
                  patch('app.memory_suggester.chat', side_effect=[result]) as classifier,
                  patch('chat.RecordRetrieval') as engine, patch('chat.chat', return_value='Ответ') as answer,
                  patch('chat.mention_subject', return_value=None), patch('chat.status_reply', return_value=None),
                  redirect_stdout(io.StringIO())):
                engine.return_value.context.return_value = []
                chat.main()
            classifier.assert_called_once()
            answer.assert_called_once()
            engine.return_value.context.assert_called_once()
            self.assertEqual(self.gate.history(), [])

    def test_cli_style_and_budget(self):
        stream = io.StringIO()
        inputs = ['Давай на ты', 'ДА', 'Отвечай кратко', 'ДА', '/new', 'Что такое SQL?',
                  '/why', '/memory', 'Теперь подробнее', '/exit']
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=inputs), patch('chat.RecordRetrieval') as engine,
              patch('chat.chat', return_value='Ответ') as model, patch('chat.status_reply', return_value=None),
              patch('chat.mention_subject', return_value=None), redirect_stdout(stream)):
            engine.return_value.context.return_value = []
            chat.main()
        self.assertIn('Обращение — на ты', stream.getvalue())
        self.assertIn('Обращайся на «ты»', stream.getvalue())
        self.assertEqual(model.call_args_list[-2].kwargs, {'max_tokens': 256})
        self.assertEqual(model.call_args_list[-1].kwargs, {})
        self.assertNotIn('1–3', model.call_args_list[-1].args[0][1]['content'])

    def test_ollama_limit_and_truncation_notice(self):
        with patch('app.ollama_client.urlopen') as http:
            http.return_value.__enter__.return_value.read.return_value = json.dumps(
                {'message': {'content': 'Текст'}, 'done_reason': 'length'}).encode()
            self.assertIn('лимит', ollama_chat([], max_tokens=256))
            self.assertEqual(json.loads(http.call_args.args[0].data)['options']['num_predict'], 256)
            ollama_chat([])
            self.assertEqual(json.loads(http.call_args.args[0].data)['options']['num_predict'], 700)

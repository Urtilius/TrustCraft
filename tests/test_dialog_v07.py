"""Offline chat scenarios using temporary databases and fixed model outputs."""
import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chat
from app.chat_memory import ChatStore, Conversation
from app.dialog import shortcut
from app.mrg_core import MemoryGate
from app.record_memory import RecordGate


class DialogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / 'test.db'

    def cli(self, *inputs, decision='G', answer='Ответ'):
        stream = io.StringIO()
        with (patch.object(chat, 'DB', self.db), patch('sys.argv', ['chat.py']),
              patch('builtins.input', side_effect=[*inputs, '/exit']),
              patch.object(chat, 'suggest', return_value=[]),
              patch.object(chat, 'chat', return_value=answer) as model,
              patch('app.record_retrieval.classify', return_value=decision) as classify,
              patch('app.record_retrieval.embed', side_effect=lambda texts: [[1.0]] * len(texts)),
              redirect_stdout(stream)):
            chat.main()
        self.calls = model.call_args_list
        self.classified = classify.call_count
        return stream.getvalue()

    def test_short_help(self):
        self.assertNotIn('/record-restore', self.cli('/help'))
        self.assertIn('/record-restore', self.cli('/help all'))

    def test_fact_and_plan_no_generation(self):
        out = self.cli('Запомни: напиток — чай', 'ДА',
                       'Запомни план доклад на 2027-01-20: сделать слайды', 'ДА', '/memory')
        self.assertIn('до 2027-01-20', out)
        self.assertIn('чай', out)
        self.assertNotIn('payload_json', out)
        self.assertNotIn('classification', out)
        self.assertFalse(self.calls)
        self.assertEqual(ChatStore(self.db).sessions()[0]['message_count'], 0)

    def test_reject_and_approve(self):
        self.cli('Я переехал в Москву.', 'нет')
        records = RecordGate(MemoryGate(self.db))
        self.assertFalse(records.candidates('general'))
        self.cli('Личный чат', 'Я переехала в Москву.', 'ДА')
        self.assertEqual(records.candidates('personal')[0]['record_key'], 'город')
        self.assertFalse(records.candidates('work'))

    def test_untrusted_or_ambiguous_text(self):
        for text in ['Я живу в Москве?', 'Он сказал: Я живу в Омске',
                     'Я не живу в Омске', 'Запомни: /search запрос', 'Запомни: API-ключ']:
            self.assertIsNone(shortcut(text))
        self.cli('Привет', answer='Запомни: город — Рига')
        self.assertFalse(RecordGate(MemoryGate(self.db)).candidates('general'))

    def test_isolate_and_resume(self):
        self.cli('Личный чат', 'МаркерОдин', '/scope работа', 'МаркерДва')
        self.assertNotIn('МаркерОдин', str(self.calls[-1]))
        store = ChatStore(self.db)
        personal = next(s['id'] for s in store.sessions() if s['scope'] == 'personal')
        self.cli('/scope work', '/resume ' + personal, 'Продолжим')
        self.assertIn('МаркерОдин', str(self.calls[-1]))
        self.assertIn('personal', str(self.calls[-1]))
        self.assertNotIn('МаркерДва', str(self.calls[-1]))

    def test_migration_old_db(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.executescript("""CREATE TABLE chat_sessions(id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                INSERT INTO chat_sessions VALUES('old','2026','2026');""")
        store = ChatStore(self.db)
        store.append('old', 'user', 'Старая фраза')
        self.assertNotIn('Старая фраза', self.cli('/resume old', 'нет'))
        self.assertIsNone(store.session_scope('old'))
        self.assertIn('Старая фраза', self.cli('/scope study:other', '/resume old', 'ДА'))
        self.assertEqual(Conversation(store, sid='old').scope, 'study:other')
        self.assertEqual(len(store.history('old')), 1)

    def test_why_freezes_selection_without_requery(self):
        out = self.cli('/fact код Пример', 'ДА', 'Какой мой код?', '/why',
                       '/recall совсем другое', '/why', decision='P')
        self.assertEqual(self.classified, 2)
        self.assertEqual(out.count('fact/код [Общий v1]'), 2)
        self.assertIn('guarded', out)
        self.assertEqual(len(self.calls), 1)

    def test_private_and_switch(self):
        out = self.cli('/fact код СЕКРЕТ', 'ДА', '/private', '/memory',
                       'Тест', '/why', 'Личный чат', 'нет', 'Продолжим')
        self.assertNotIn('СЕКРЕТ', out.split('Приватный чат в RAM.')[-1])
        self.assertNotIn('СЕКРЕТ', str(self.calls))
        self.assertEqual(self.classified, 0)
        self.assertIn('Тест', str(self.calls[-1]))
        self.assertEqual(ChatStore(self.db).sessions()[0]['message_count'], 0)

    def test_why_reset_and_no_history_across_scopes(self):
        out = self.cli('/scope personal', '/plan доклад none МАРКЕР', 'ДА',
                       'Какой статус у моего плана доклад?', '/why', '/scope work',
                       '/why', 'Что такое доклад?', decision='P')
        self.assertIn('пока нет ответа', out)
        self.assertIn('plan/доклад', out)
        self.assertNotIn('МАРКЕР', str(self.calls))

    def test_declined_lookup(self):
        out = self.cli('/fact цвет Синий', 'ДА', 'Какой цвет?', 'нет', '/why', decision='U')
        self.assertIn('нет согласия', out)
        self.assertNotIn('Синий', str(self.calls))

    def test_legacy_style_and_advanced_scope(self):
        out = self.cli('/scope study:programming', '/remember response_length detailed',
                       'ДА', '/memory', '/scope study:other', '/memory')
        self.assertIn('подробно', out)
        self.assertIn('Пока нет записей', out)
        self.assertNotIn('classification', out)

    def test_mention_does_not_invent_history(self):
        q = 'Рассказывал ли я о курсовой работе?'
        with patch('app.record_retrieval.RecordRetrieval._similarities', side_effect=AssertionError):
            out = self.cli('/plan курсовая none Подготовить эксперимент MRG', 'ДА',
                           '/new', q, '/why', '/recall ' + q, decision='P')
        self.assertIn('В этом чате пока нет предыдущих сообщений.', out)
        self.assertIn('В памяти есть план «курсовая» — «Подготовить эксперимент MRG»', out)
        self.assertIn('plan/курсовая [Общий v1] · форма ключа', out)
        self.assertIn('plan/курсовая [general v1]', out)
        self.assertFalse(self.calls)

    def test_mention_does_not_bypass_gate(self):
        with patch.object(RecordGate, 'candidates', side_effect=AssertionError):
            for decision in ('G', 'U', 'INVALID'):
                confirm = ['нет'] if decision == 'U' else []
                out = self.cli('Говорила ли я о дипломной работе?', *confirm, decision=decision)
                self.assertIn('Другие чаты я не проверял.', out)
                self.assertFalse(self.calls)

    def test_mention_ambiguity_and_inheritance(self):
        self.cli('/plan курсовая none СЕКРЕТ', 'ДА', '/fact курсовой ДРУГОЕ', 'ДА')
        out = self.cli('/scope work', 'Я уже рассказывал тебе о курсовой?', '/why', decision='P')
        self.assertIn('нет однозначного совпадения', out)
        self.assertNotIn('СЕКРЕТ', out)
        self.assertNotIn('ДРУГОЕ', out)

    def test_private_mention_only_user_evidence(self):
        with patch.object(RecordGate, 'candidates', side_effect=AssertionError):
            out = self.cli('/private', 'Здравствуйте', 'Писал ли я о курсовой?', '/why',
                           answer='Вы писали о курсовой')
            self.assertIn('не удалось подтвердить', out)
            self.assertIn('сообщений истории: 2', out)
            out = self.cli('/private', 'Я пишу курсовую работу', 'Писал ли я о курсовой?')
            self.assertIn('Да, вы упоминали', out)
            self.assertEqual(self.classified, 0)
            self.assertFalse(any(s['message_count'] for s in ChatStore(self.db).sessions()))

    def test_mention_statement_is_still_chat(self):
        self.cli('Я писал о курсовой.', 'Расскажи о курсовой работе.')
        self.assertEqual(len(self.calls), 2)

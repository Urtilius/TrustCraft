import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.memory_suggester import eligible,decode_candidates,suggest
from app.chat_memory import ChatStore,Conversation
from app.mrg_core import MemoryGate
from chat import maybe_suggest_preferences

class SuggestionTests(unittest.TestCase):
    def test_direct_statement(self):
        s='Мне удобнее, когда ты общаешься со мной на русском и отвечаешь кратко'
        self.assertTrue(eligible(s))
        raw=json.dumps({'preferences':[{'key':'response_language','value':'ru'},{'key':'response_length','value':'short'}]})
        self.assertEqual(suggest(s,llm=lambda _:raw),[('response_language','ru'),('response_length','short')])

    def test_no_private_llm_call(self):
        def forbidden(_): raise AssertionError('LLM should not be called')
        self.assertEqual(suggest('Отвечай кратко',private=True,llm=forbidden),[])

    def test_not_personal_detail(self):
        self.assertFalse(eligible('Я поссорился с другом, запомни это.'))
        self.assertFalse(eligible('Я думаю, что стоит переехать.'))
        self.assertFalse(eligible('Он предпочитает краткие ответы.'))

    def test_quote_and_negation(self):
        self.assertFalse(eligible('«Отвечай кратко», — так сказал друг.'))
        self.assertFalse(eligible('Не отвечай кратко'))

    def test_invalid_json_or_unknown_value(self):
        self.assertEqual(decode_candidates('```json\n{}\n```','Отвечай кратко'),[])
        self.assertEqual(decode_candidates('{"preferences":[{"key":"delete_files","value":"yes"}]}','Отвечай кратко'),[])

    def test_hallucinated_value_blocked(self):
        raw='{"preferences":[{"key":"response_length","value":"detailed"}]}'
        self.assertEqual(decode_candidates(raw,'Отвечай кратко'),[])

    def test_conflicting_surface_evidence_blocked(self):
        raw='{"preferences":[{"key":"response_length","value":"short"}]}'
        self.assertEqual(decode_candidates(raw,'Отвечай кратко или подробно'),[])

    def test_single_key_no_duplicate(self):
        raw='{"preferences":[{"key":"response_length","value":"short"},{"key":"response_length","value":"short"}]}'
        self.assertEqual(decode_candidates(raw,'Отвечай кратко'),[('response_length','short')])

    def test_no_write_without_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'test.db'
            gate=MemoryGate(db)
            conversation=Conversation(ChatStore(db))
            with patch('chat.suggest',return_value=[('response_length','short')]),patch('builtins.input',return_value='нет'),patch('builtins.print'):
                maybe_suggest_preferences(gate,conversation,'general','Отвечай кратко')
            self.assertIsNone(gate.resolve('response_length','general'))

    def test_save_after_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'test.db'
            gate=MemoryGate(db)
            conversation=Conversation(ChatStore(db))
            with patch('chat.suggest',return_value=[('response_length','short')]),patch('builtins.input',return_value='ДА'),patch('builtins.print'):
                maybe_suggest_preferences(gate,conversation,'general','Отвечай кратко')
            self.assertEqual(gate.resolve('response_length','general'),'short')

    def test_private_no_proposal(self):
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'test.db'
            gate=MemoryGate(db)
            conversation=Conversation(ChatStore(db),private=True)
            with patch('chat.suggest',side_effect=AssertionError('must not suggest')):
                maybe_suggest_preferences(gate,conversation,'personal','Отвечай кратко')
            self.assertEqual(gate.active(),[])

if __name__=='__main__': unittest.main()

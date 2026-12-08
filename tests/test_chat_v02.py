import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.chat_memory import ChatStore, Conversation
from app.mrg_core import MemoryGate
from chat import build_messages,style_instructions
from app.ollama_client import chat as ollama_chat


class ChatMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=Path(self.tmp.name)/'test.db'
        self.store=ChatStore(self.db)
        self.gate=MemoryGate(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_persistent_session(self):
        s=Conversation(self.store)
        s.append('user','Привет')
        s.append('assistant','Здравствуйте')
        recovered=Conversation(self.store,sid=s.id)
        self.assertEqual(recovered.history(),[{'role':'user','content':'Привет'},{'role':'assistant','content':'Здравствуйте'}])

    def test_private_does_not_write_messages(self):
        existing=len(self.store.sessions())
        p=Conversation(self.store,private=True)
        p.append('user','очень личная история')
        p.append('assistant','ответ')
        self.assertEqual(len(p.history()),2)
        self.assertEqual(len(self.store.sessions()),existing)
        self.assertIsNone(p.id)

    def test_private_cannot_resume(self):
        with self.assertRaises(ValueError):
            Conversation(self.store,private=True,sid='whatever')

    def test_delete_cascades(self):
        s=Conversation(self.store)
        s.append('user','привет')
        self.assertTrue(self.store.delete_session(s.id))
        self.assertEqual(self.store.history(s.id),[])

    def test_invalid_session_cannot_append(self):
        with self.assertRaises(ValueError):
            self.store.append('missing','user','hello')

    def test_mrg_preferences_in_chat(self):
        pid,_=self.gate.propose('response_length','short','general')
        self.gate.decide(pid,True)
        pid,_=self.gate.propose('response_length','detailed','study:programming')
        self.gate.decide(pid,True)
        self.assertIn('кратко',style_instructions(self.gate,'personal'))
        self.assertIn('подробные',style_instructions(self.gate,'study:programming'))
        s=Conversation(self.store,private=True)
        messages=build_messages(self.gate,s,'study:programming','Объясни классы')
        self.assertEqual(messages[-1]['content'],'Объясни классы')
        self.assertEqual(messages[-1]['role'],'user')
        self.assertIn('подробные',messages[1]['content'])

    def test_history_order_limit(self):
        s=Conversation(self.store)
        for i in range(15):
            s.append('user',str(i))
        self.assertEqual([m['content'] for m in s.history(limit=3)],['12','13','14'])

    def test_ollama_payload_and_response(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def read(self): return b'{"message":{"content":"Hello"}}'
        captured=[]
        def fake_urlopen(request,timeout):
            captured.append((request,timeout))
            return FakeResponse()
        with patch('app.ollama_client.urlopen',side_effect=fake_urlopen):
            self.assertEqual(ollama_chat([{'role':'user','content':'test'}]),'Hello')
        import json
        obj=json.loads(captured[0][0].data)
        self.assertFalse(obj['think'])
        self.assertFalse(obj['stream'])
        self.assertEqual(obj['model'],'qwen3.5:4b-q4_K_M')
        self.assertEqual(captured[0][0].full_url,'http://127.0.0.1:11434/api/chat')


if __name__=='__main__':
    unittest.main()

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

path=Path(__file__).with_name('compare_v2.py')
spec=importlib.util.spec_from_file_location('tc_compare_v2',path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class Tests(unittest.TestCase):
    def test_tasks_and_scoring(self):
        self.assertEqual(len(m.TASKS),8)
        for task in m.TASKS:
            self.assertTrue(m.score(task,task['expected']))
    def test_json(self):
        self.assertIsNone(m.parse_answer('not JSON'))
        self.assertEqual(m.parse_answer('{"ok":true}'),{'ok':True})
    def test_request_has_top_level_think_false(self):
        with mock.patch.object(m,'request_json', return_value={'message':{'content':'{"fact":"короткие ответы","confirmed":true}','thinking':''},'eval_count':12}) as req:
            r,detail=m.run_once('http://127.0.0.1:11434','fake',m.TASKS[0],1,20,4096,512,False)
            self.assertTrue(r['passed'])
            self.assertIs(req.call_args.args[1]['think'],False)
            self.assertNotIn('think',req.call_args.args[1]['options'])
    def test_thinking_is_separate(self):
        with mock.patch.object(m,'request_json',return_value={'message':{'content':'', 'thinking':'analysis...'},'eval_count':512,'done_reason':'length'}):
            r,_=m.run_once('http://127.0.0.1:11434','fake',m.TASKS[0],1,20,4096,512,False)
            self.assertFalse(r['passed']);self.assertEqual(r['thinking_chars'],11)
    def test_http_failure_captured(self):
        with mock.patch.object(m,'request_json',side_effect=RuntimeError('HTTP 500: model error')):
            r,_=m.run_once('http://127.0.0.1:11434','fake',m.TASKS[0],1,20,4096,512,False)
            self.assertIn('500',r['error']);self.assertEqual(r['json_valid'],0)
    def test_persists_files(self):
        with tempfile.TemporaryDirectory() as d:
            m.persist([{'model':'x','round':1,'task':'t','passed':1}],Path(d),'test',{})
            self.assertTrue((Path(d)/'test_v2_results.json').is_file())
            self.assertTrue((Path(d)/'test_v2_results.csv').is_file())

if __name__=='__main__':unittest.main()

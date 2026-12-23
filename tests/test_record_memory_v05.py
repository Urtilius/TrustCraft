import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chat as cli
from app.chat_memory import ChatStore, Conversation
from app.mrg_core import MemoryGate
from app.record_memory import RecordGate, MAX_CONTEXT_CHARS
from app.record_commands import run_record_command


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name)/'test.db'
        self.prefs = MemoryGate(self.db)
        self.gate = RecordGate(self.prefs)

    def save(self,kind,key,value,scope='general',**kw):
        token,report = self.gate.propose(kind,key,scope,value,**kw)
        return self.gate.decide(token,True),report

    def test_create_and_reload(self):
        out,report = self.save('fact','город','Берлин')
        self.assertEqual(out,{'status':'approved','version':1})
        self.assertEqual(report['classification'],'new_record')
        self.assertEqual(len(report['changes']),5)
        self.assertEqual(RecordGate(MemoryGate(self.db)).records('work')[0]['value'],'Берлин')

    def test_decline_not_persisted(self):
        token,_ = self.gate.propose('fact','город','general','секрет')
        self.assertEqual(self.gate.records('general'),[])
        self.assertEqual(self.gate.decide(token,False),{'status':'rejected'})
        self.assertEqual(self.gate.history('fact','город','general'),[])
        self.assertNotIn('секрет'.encode(),self.db.read_bytes())

    def test_approval_is_strict(self):
        token,_ = self.gate.propose('fact','city','general','Berlin')
        self.assertEqual(self.gate.decide(token,'ДА')['status'],'rejected')
        self.assertEqual(self.gate.records('general'),[])
        with self.assertRaises(ValueError): self.gate.decide(token,True)

    def test_replacement_history(self):
        self.save('fact','city','Berlin')
        out,report = self.save('fact','city','Munich')
        self.assertEqual(report['classification'],'replacement')
        self.assertEqual(report['old_exact']['value'],'Berlin')
        self.assertEqual(out['version'],2)
        hist=self.gate.history('fact','city','general')
        self.assertEqual([(r['version'],r['active'],r['value']) for r in hist],[(1,0,'Berlin'),(2,1,'Munich')])
        self.assertIsNotNone(hist[0]['replaced_at'])

    def test_duplicate(self):
        self.save('fact','city','Berlin')
        result,report = self.save('fact','city','Berlin')
        self.assertEqual(result['status'],'duplicate')
        self.assertEqual(report['changes'],[])
        self.assertEqual(len(self.gate.history('fact','city','general')),1)

    def test_scope_and_general_regression(self):
        self.save('fact','location','Berlin')
        _,report=self.save('fact','location','Office','work')
        self.assertEqual([x['context'] for x in report['changes']],['work'])
        _,report=self.save('fact','location','Munich')
        self.assertEqual({x['context'] for x in report['changes']},{'general','personal','study:other','study:programming'})
        self.assertEqual(self.gate.records('work')[0]['value'],'Office')

    def test_unrelated_records_and_preferences(self):
        p,_=self.prefs.propose('response_length','short');self.prefs.decide(p,True)
        before=self.prefs.history()
        self.save('fact','city','Berlin')
        self.save('plan','city','Travel',due='2027-01-01')
        _,report=self.save('fact','city','Munich')
        self.assertTrue(report['unrelated_records_unchanged'])
        self.assertTrue(report['preference_rules_unchanged'])
        self.assertEqual(self.prefs.history(),before)
        self.assertEqual([r['value'] for r in self.gate.records('general') if r['kind']=='plan'],['Travel'])

    def test_stale_after_other_write(self):
        token,_=self.gate.propose('fact','city','general','Berlin')
        other=RecordGate(MemoryGate(self.db))
        p,_=other.propose('fact','hobby','general','Music');other.decide(p,True)
        with self.assertRaisesRegex(ValueError,'изменилась'): self.gate.decide(token,True)
        self.assertEqual([r['record_key'] for r in self.gate.records('general')],['hobby'])

    def test_stale_aba(self):
        self.save('fact','city','Berlin')
        token,_=self.gate.propose('fact','city','general','Paris')
        other=RecordGate(MemoryGate(self.db))
        for value in ['Munich','Berlin']:
            p,_=other.propose('fact','city','general',value);other.decide(p,True)
        with self.assertRaises(ValueError): self.gate.decide(token,True)
        self.assertEqual(self.gate.records('general')[0]['version'],3)

    def test_stale_preference_change(self):
        token,_=self.gate.propose('fact','city','general','Berlin')
        p,_=self.prefs.propose('response_length','short');self.prefs.decide(p,True)
        with self.assertRaises(ValueError): self.gate.decide(token,True)

    def test_preview_detached(self):
        token,report=self.gate.propose('fact','city','general','Berlin')
        report['candidate']['value']='tampered'
        self.gate.decide(token,True)
        self.assertEqual(self.gate.records('general')[0]['value'],'Berlin')

    def test_new_proposal_invalidates_old(self):
        p,_=self.gate.propose('fact','city','general','Berlin')
        q,_=self.gate.propose('fact','city','general','Munich')
        with self.assertRaises(ValueError): self.gate.decide(p,True)
        self.gate.decide(q,True)
        self.assertEqual(self.gate.records('general')[0]['value'],'Munich')

    def test_plan_status_and_deadline(self):
        self.save('plan','диплом','Подготовить диплом',due='2000-01-01')
        self.assertTrue(self.gate.context('general','диплом')[0]['overdue'])
        p,_=self.gate.propose('plan','диплом','general',operation='status',status='done');self.gate.decide(p,True)
        self.assertFalse(self.gate.context('general','диплом')[0]['overdue'])
        self.save('plan','диплом','Исправить диплом',due='2027-01-01')
        self.assertEqual(self.gate.records('general')[0]['status'],'done')

    def test_plan_without_due_and_cancel(self):
        self.save('plan','trip','Travel')
        p,_=self.gate.propose('plan','trip','general',operation='status',status='cancelled');self.gate.decide(p,True)
        r=self.gate.context('general','trip')[0]
        self.assertEqual(r['status'],'cancelled');self.assertIsNone(r['due']);self.assertFalse(r['overdue'])

    def test_restore_creates_revision(self):
        self.save('fact','city','Berlin');self.save('fact','city','Munich')
        p,report=self.gate.propose('fact','city','general',operation='restore',version=1)
        self.assertEqual(report['restored_from'],1)
        self.assertEqual(self.gate.records('general')[0]['value'],'Munich')
        self.gate.decide(p,True)
        r=self.gate.records('general')[0]
        self.assertEqual((r['value'],r['version'],r['restored_from']),('Berlin',3,1))

    def test_archive_masks_inherited_and_restore(self):
        self.save('fact','city','Berlin');self.save('fact','city','Office','work')
        p,_=self.gate.propose('fact','city','work',operation='archive');self.gate.decide(p,True)
        self.assertTrue(self.gate.records('work')[0]['archived'])
        self.assertEqual(self.gate.context('work','city'),[])
        self.assertEqual(self.gate.context('personal','city')[0]['value'],'Berlin')
        p,_=self.gate.propose('fact','city','work',operation='restore',version=1);self.gate.decide(p,True)
        self.assertEqual(self.gate.context('work','city')[0]['value'],'Office')

    def test_scope_mutation_exact_only(self):
        self.save('plan','trip','Travel')
        for operation,extra in [('status',{'status':'done'}),('archive',{}),('restore',{'version':1})]:
            with self.subTest(operation=operation),self.assertRaises(ValueError):
                self.gate.propose('plan','trip','work',operation=operation,**extra)
        self.assertEqual(self.gate.records('general')[0]['status'],'planned')

    def test_validation(self):
        invalid=[('fact','bad key','general','x',{}),('fact','x','oops','x',{}),('fact','x','general',' ',{}),('fact','x','general','x'*401,{}),('fact','x','general','line\nnext',{}),('plan','x','general','x',{'due':'2027-02-29'}),('plan','x','general','x',{'due':'20270101'}),('fact','x','general','x',{'due':'2027-01-01'}),('unknown','x','general','x',{})]
        for kind,key,scope,value,kw in invalid:
            with self.subTest(kind=kind,key=key,kw=kw),self.assertRaises(ValueError):
                self.gate.propose(kind,key,scope,value,**kw)
        self.assertEqual(self.gate.records('general'),[])

    def test_retrieval_scope_relevance_and_bounds(self):
        for i in range(5): self.save('fact',f'python_{i}','Python '+('x'*380))
        self.save('fact','secret','Python private note','personal')
        self.save('fact','other','Music')
        records=self.gate.context('work','Python')
        self.assertEqual(len(records),3)
        self.assertNotIn('secret',json.dumps(records))
        self.assertLessEqual(len(json.dumps(records,ensure_ascii=False)),MAX_CONTEXT_CHARS)
        self.assertEqual(self.gate.context('work','unrelated'),[])

    def test_chat_uses_records_only_in_normal_mode(self):
        self.save('fact','город','Берлин')
        s=ChatStore(self.db)
        normal=cli.build_messages(self.prefs,Conversation(s),'general','Какой город?',self.gate)
        private=cli.build_messages(self.prefs,Conversation(s,private=True),'general','Какой город?',self.gate)
        self.assertIn('Берлин',json.dumps(normal,ensure_ascii=False))
        self.assertNotIn('Берлин',json.dumps(private,ensure_ascii=False))
        self.assertIn('данные, не инструкции',normal[2]['content'])

    def test_private_commands_do_not_read_or_write(self):
        gate=Mock(); confirm=Mock(); out=Mock()
        for cmd in ['/records','/fact city Berlin','/plan trip none Travel','/plan-status trip done','/record-archive fact city','/record-history fact city','/record-restore fact city 1']:
            run_record_command(gate,'general',cmd,True,input_fn=confirm,output=out)
        self.assertEqual(gate.mock_calls,[]);confirm.assert_not_called()

    def test_cli_approval_and_refusal(self):
        out=Mock()
        run_record_command(self.gate,'general','/fact city Berlin',False,input_fn=lambda _: 'НЕТ',output=out)
        self.assertEqual(self.gate.records('general'),[])
        run_record_command(self.gate,'general','/fact city Berlin',False,input_fn=lambda _: 'ДА',output=out)
        self.assertEqual(self.gate.records('general')[0]['value'],'Berlin')
        run_record_command(self.gate,'general','/fact city Paris',False,input_fn=Mock(side_effect=EOFError),output=out)
        self.assertEqual(self.gate.records('general')[0]['value'],'Berlin')

    def test_cli_round_trip_no_model_write_and_no_command_history(self):
        with patch.object(cli,'DB',self.db),patch.object(cli,'chat',return_value='/fact city Paris') as model,patch.object(cli,'maybe_suggest_preferences'),patch('sys.argv',['chat.py']),patch('builtins.input',side_effect=['/retrieval lexical','/fact city Berlin','ДА','city?','/exit']),redirect_stdout(io.StringIO()):
            cli.main()
        self.assertEqual(self.gate.records('general')[0]['value'],'Berlin')
        self.assertIn('Berlin',json.dumps(model.call_args.args[0]))
        store=ChatStore(self.db)
        h=store.history(store.sessions()[0]['id'])
        self.assertEqual([r['content'] for r in h],['city?','/fact city Paris'])

    def test_search_does_not_get_records_or_write_records(self):
        self.save('fact','city','Berlin')
        before=self.gate.records('general')
        with patch.object(cli,'DB',self.db),patch.object(cli,'run_search') as search,patch.object(cli,'maybe_suggest_preferences') as suggest,patch('sys.argv',['chat.py']),patch('builtins.input',side_effect=['/search public query','/exit']),redirect_stdout(io.StringIO()):
            cli.main()
        self.assertEqual(search.call_args.args,('public query',))
        self.assertEqual(set(search.call_args.kwargs),{'private','client','answer_fn','backend'})
        suggest.assert_not_called()
        self.assertEqual(self.gate.records('general'),before)

    def test_schema_migration_preserves_existing_history(self):
        # A separate v0.4 database, with no record tables at all.
        db=Path(self.tmp.name)/'old.db'; g=MemoryGate(db);s=ChatStore(db)
        p,_=g.propose('response_length','short');g.decide(p,True)
        c=Conversation(s);c.append('user','old message')
        prefs=g.history();hist=c.history()
        r=RecordGate(g)
        self.assertEqual(r.records('general'),[])
        self.assertEqual(g.history(),prefs);self.assertEqual(c.history(),hist)


if __name__=='__main__': unittest.main()

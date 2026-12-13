"""Offline regression tests for explicit official API providers."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import chat as cli
from app import web_search as ws
from app.chat_memory import ChatStore

WIKI = json.dumps({'query': {'search': [
    {'pageid': 42, 'title': 'Python', 'snippet': '<span class="searchmatch">Python</span> &amp; programming'},
    {'pageid': 'https://other.invalid/', 'title': 'bad', 'snippet': 'bad'},
]}}).encode()
ARXIV = b'''<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2310.08560v2</id><title>MemGPT</title><summary>Virtual context management.</summary></entry>
<entry><id>https://other.invalid/abs/123</id><title>bad</title><summary>bad</summary></entry></feed>'''


class HybridTests(unittest.TestCase):
    def test_wiki_fixed_endpoint_and_plain_excerpt(self):
        with patch.object(ws, '_get_public_api', return_value=WIKI) as http, patch.object(ws, '_ddgs_text') as ddgs:
            items = ws.DDGSSearch().search('Python programming language', backend='wikipedia')
        url, args, accept = http.call_args.args
        self.assertEqual(url, 'https://en.wikipedia.org/w/api.php')
        self.assertEqual(args['srsearch'], 'Python programming language')
        self.assertEqual(args['srlimit'], 5)
        self.assertEqual(accept, 'application/json')
        self.assertEqual(items, [ws.SearchResult('Python', 'https://en.wikipedia.org/?curid=42', 'Python & programming')])
        ddgs.assert_not_called()

    def test_russian_wiki(self):
        with patch.object(ws, '_get_public_api', return_value=WIKI) as http:
            result = ws.DDGSSearch().search('Язык Python', backend='wikipedia')
        self.assertEqual(http.call_args.args[0], 'https://ru.wikipedia.org/w/api.php')
        self.assertEqual(result[0].url, 'https://ru.wikipedia.org/?curid=42')

    def test_arxiv_search_and_canonical_link(self):
        with patch.object(ws, '_get_public_api', return_value=ARXIV) as http, patch.object(ws, '_ddgs_text') as ddgs:
            result = ws.DDGSSearch().search('MemGPT memory', backend='arxiv')
        self.assertEqual(http.call_args.args[0], 'https://export.arxiv.org/api/query')
        self.assertEqual(http.call_args.args[1]['search_query'], 'all:"MemGPT" AND all:"memory"')
        self.assertEqual(result, [ws.SearchResult('MemGPT','https://arxiv.org/abs/2310.08560v2','Virtual context management.')])
        ddgs.assert_not_called()

    def test_malformed_provider_data(self):
        for backend, payload in [('wikipedia', b'{'), ('wikipedia', b'{"error":{}}'), ('arxiv', b'<bad>'), ('arxiv', b'<!DOCTYPE feed [<!ENTITY x "a">]><feed/>')]:
            with self.subTest(backend=backend, payload=payload), patch.object(ws, '_get_public_api', return_value=payload) as http, patch.object(ws, '_ddgs_text') as ddgs:
                with self.assertRaises(ws.SearchError):
                    ws.DDGSSearch().search('query', backend=backend)
                http.assert_called_once()
                ddgs.assert_not_called()

    def test_empty_api_results(self):
        with patch.object(ws, '_get_public_api', return_value=b'{"query":{"search":[]}}'):
            self.assertEqual(ws.DDGSSearch().search('query', backend='wikipedia'), [])

    def test_official_request_is_bounded_and_encoded(self):
        response = io.BytesIO(WIKI)
        opener = Mock(); opener.open.return_value = response
        with patch.object(ws, 'build_opener', return_value=opener) as factory:
            self.assertEqual(ws._get_public_api('https://en.wikipedia.org/w/api.php', {'srsearch':'a&b'}, 'application/json'), WIKI)
        request = opener.open.call_args.args[0]
        self.assertEqual(parse_qs(urlsplit(request.full_url).query), {'srsearch':['a&b']})
        self.assertIn('TrustCraft', request.get_header('User-agent'))
        self.assertEqual(opener.open.call_args.kwargs['timeout'],15)
        self.assertIsInstance(factory.call_args.args[0], ws._NoRedirect)
        self.assertIsNone(factory.call_args.args[0].redirect_request(None,None,302,'',{},'https://other.invalid'))

    def test_unapproved_endpoint_and_large_payload(self):
        with patch.object(ws, 'build_opener') as opener:
            with self.assertRaises(ws.SearchError): ws._get_public_api('https://other.invalid/', {}, 'application/json')
            opener.assert_not_called()
            opener.return_value.open.return_value = io.BytesIO(b'x'*(ws.MAX_RESPONSE+1))
            with self.assertRaises(ws.SearchError): ws._get_public_api('https://en.wikipedia.org/w/api.php', {}, 'application/json')

    def test_http_failure_no_retry(self):
        opener = Mock(); opener.open.side_effect = HTTPError('https://example.invalid',429,'secret',{},io.BytesIO(b'secret'))
        with patch.object(ws,'build_opener',return_value=opener):
            with self.assertRaisesRegex(ws.SearchError,'HTTP 429') as ctx:
                ws.DDGSSearch().search('query',backend='wikipedia')
            self.assertNotIn('secret',str(ctx.exception))
            opener.open.assert_called_once()

    def test_private_and_denial_block_both_apis(self):
        for backend in ('wikipedia','arxiv'):
            for private, answer in ((True,'ПОИСК'),(False,'нет')):
                with self.subTest(backend=backend,private=private), patch.object(ws,'_get_public_api') as http:
                    llm = Mock(); ws.run_search('question',private=private,client=ws.DDGSSearch(),answer_fn=llm,backend=backend,confirm=lambda _:answer,output=Mock())
                    http.assert_not_called(); llm.assert_not_called()

    def test_science_cli_is_ephemeral(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'test.db'
            fake=Mock(search=Mock(return_value=[ws.SearchResult('Paper','https://arxiv.org/abs/123','Abstract')]))
            def run(*args,**kwargs): return ws.run_search(*args,**kwargs,confirm=lambda _:'ПОИСК')
            with patch.object(cli,'DB',db), patch.object(cli,'DDGSSearch',return_value=fake), patch.object(cli,'chat',return_value='Summary [1]'), patch.object(cli,'run_search',side_effect=run), patch.object(cli,'maybe_suggest_preferences') as suggest, patch('sys.argv',['chat.py']), patch('builtins.input',side_effect=['/search-science MemGPT','/exit']), redirect_stdout(io.StringIO()):
                cli.main()
            fake.search.assert_called_once_with('MemGPT',backend='arxiv')
            suggest.assert_not_called()
            self.assertEqual(sum(s['message_count'] for s in ChatStore(db).sessions()),0)
            self.assertEqual(cli.MemoryGate(db).active(),[])

    def test_cross_provider_limit(self):
        client=ws.DDGSSearch()
        with patch.object(ws,'_wiki_text',return_value=[]), patch.object(ws,'_arxiv_text') as arxiv:
            client.search('query',backend='wikipedia')
            with self.assertRaises(ws.SearchError): client.search('query',backend='arxiv')
            arxiv.assert_not_called()

    def test_arxiv_preview_is_exact_expression(self):
        output=Mock(); client=Mock(search=Mock(return_value=[]))
        ws.run_search('MemGPT memory',private=False,client=client,answer_fn=Mock(),backend='arxiv',confirm=lambda _:'ПОИСК',output=output)
        self.assertIn('all:"MemGPT" AND all:"memory"','\n'.join(c.args[0] for c in output.call_args_list))
        client.search.assert_called_once_with('MemGPT memory',backend='arxiv')

if __name__ == '__main__': unittest.main()

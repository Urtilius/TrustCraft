"""Local-only Ollama /api/chat client; never runs model output."""
import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ENDPOINT='http://127.0.0.1:11434/api/chat'
MODEL='qwen3.5:4b-q4_K_M'
LIMIT_NOTICE = '[Достигнут лимит генерации. Ответ может быть неполным.]'


def chat(messages,model=MODEL,timeout=180,*,max_tokens=700,response_schema=None):
    payload={
        'model':model,
        'messages':messages,
        'stream':False,
        'think':False,
        'options':{'temperature':0.3,'num_ctx':4096,'num_predict':max_tokens},
    }
    if response_schema is not None:
        payload['format'] = response_schema
        payload['options']['temperature'] = 0
    data=json.dumps(payload,ensure_ascii=False).encode('utf-8')
    req=Request(ENDPOINT,data=data,headers={'Content-Type':'application/json'},method='POST')
    try:
        with urlopen(req,timeout=timeout) as res:
            result=json.loads(res.read().decode('utf-8'))
    except HTTPError as e:
        try:
            detail=e.read(1200).decode('utf-8',errors='replace')
        except Exception:
            detail=''
        raise RuntimeError(f'Ollama HTTP {e.code}: {detail}') from e
    except (OSError, HTTPException) as e:
        raise RuntimeError('Нет ответа от локального Ollama. Проверьте, что сервер запущен.') from e
    if not isinstance(result, dict) or not isinstance(result.get('message'), dict):
        raise RuntimeError('Ollama вернул неожиданный формат ответа')
    if response_schema is not None and result.get('done_reason') == 'length':
        raise RuntimeError('Ollama не завершил разбор настроек')
    content=result['message'].get('content','')
    if not isinstance(content,str) or not content.strip():
        raise RuntimeError('Ollama вернул пустой текстовый ответ')
    if result.get('done_reason') == 'length':
        return content.strip() + '\n' + LIMIT_NOTICE
    return content.strip()

"""Local-only Ollama /api/chat client; never runs model output."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ENDPOINT='http://127.0.0.1:11434/api/chat'
MODEL='qwen3.5:4b-q4_K_M'


def chat(messages,model=MODEL,timeout=180):
    payload={
        'model':model,
        'messages':messages,
        'stream':False,
        'think':False,
        'options':{'temperature':0.3,'num_ctx':4096,'num_predict':700},
    }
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
    except (URLError,TimeoutError) as e:
        raise RuntimeError('Нет ответа от локального Ollama. Проверьте, что сервер запущен.') from e
    content=result.get('message',{}).get('content','')
    if not isinstance(content,str) or not content.strip():
        raise RuntimeError('Ollama вернул пустой текстовый ответ')
    return content.strip()

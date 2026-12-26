"""Small manual check of local Qwen on synthetic prompts. Does not open SQLite."""
from time import perf_counter

from app.memory_suggester import direct_style, eligible, suggest
from app.ollama_client import MODEL

CASES = (
    ('Можешь перестать мне выкать?', [('address', 'informal')]),
    ('Хочу менее формального общения', [('tone', 'friendly')]),
    ('Общайся со мной как с другом', [('tone', 'friendly')]),
    ('Мне легче, когда ты начинаешь с азов', [('explanation_level', 'beginner')]),
    ('Мне проще понимать теорию, когда ты показываешь её на практике', [('examples', 'on')]),
    ('Я предпочитаю ответы в пару предложений', [('response_length', 'short')]),
    ('Давай дальше вести диалог на языке Шекспира', [('response_language', 'en')]),
    ('Мне легче читать, когда каждая мысль идёт отдельным пунктом', [('answer_format', 'bullets')]),
    ('Мне нравится, когда ты отвечаешь по существу в двух словах и обращаешься на вы',
     [('response_length', 'short'), ('address', 'formal')]),
    ('Мне нравится зелёный чай', []),
    ('Я хочу выучить английский', []),
    ('Можешь объяснить, что такое деловой стиль?', []),
    ('В этот раз отвечай кратко', []),
    ('Он сказал: «Давай на ты»', []),
    ('Мне нужен список литературы по информатике', []),
)


def main():
    print(f'{MODEL} · синтетические фразы · без базы данных')
    hits = false = errors = positives = negatives = 0
    for i, (text, expected) in enumerate(CASES, 1):
        route = 'шаблон' if direct_style(text) else 'Qwen' if eligible(text) else 'фильтр'
        start = perf_counter()
        try:
            actual = suggest(text)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            print(f'{i:02} ошибка {route}: {type(exc).__name__} (проверь Ollama)')
            errors += 1
            if errors == 2:
                print('Проверка прервана после двух ошибок. Итог не рассчитан.')
                return 1
            continue
        ok = set(expected) == set(actual)
        if expected:
            positives += 1
            hits += ok
        else:
            negatives += 1
            false += not ok
        print(f'{i:02} {route} {"OK" if ok else "MISS"} {perf_counter()-start:.2f} с · {text}')
        if not ok:
            print(f'   ожидалось {expected}, получено {actual}')
    print(f'Точное совпадение {hits}/{positives} · ложные предложения {false}/{negatives} · ошибки {errors}')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())

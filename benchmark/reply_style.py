"""Paired style probes for local Ollama. Only temporary data and synthetic prompts."""
import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from app.chat_memory import ChatStore, Conversation
from app.dialog import STYLE, describe
from app.mrg_core import MemoryGate
from app.ollama_client import LIMIT_NOTICE, MODEL
from chat import model_reply


PAIRS = (
    ('response_length', 'short', 'detailed', 'Объясни, как работает двоичный поиск и когда его применяют.'),
    ('response_language', 'ru', 'en', 'Зачем растениям нужен солнечный свет?'),
    ('answer_format', 'plain', 'bullets', 'Назови три способа проверить, что программа работает правильно.'),
    ('examples', 'off', 'on', 'Объясни, что такое переменная в программировании.'),
    ('address', 'informal', 'formal', 'Обратись ко мне напрямую и скажи, что я могу начать с малого. Используй личное местоимение.'),
    ('tone', 'friendly', 'professional', 'Я волнуюсь перед первым выступлением. Дай один совет в двух предложениях.'),
    ('explanation_level', 'beginner', 'advanced', 'Объясни в трёх предложениях, как работает индекс в базе данных.'),
)
EXAMPLE = re.compile(r'\b(?:например|пример|к примеру|for example|example)\b', re.I)
LIST_ITEM = re.compile(r'^\s*(?:[-*•+]|\d+[.)])\s+\S', re.M)


def check_pair(key, first, second):
    """Observable differences, not a score for factual accuracy or prose quality."""
    if first.endswith(LIMIT_NOTICE) or second.endswith(LIMIT_NOTICE):
        # Manual pairs must stay outside the automatic denominator.
        manual = key in ('tone', 'explanation_level')
        return (None if manual else False), 'Достигнут лимит генерации, сравнение неполное'
    if key == 'response_length':
        a, b = len(first.split()), len(second.split())
        return 0 < a < b, f'слов {a} / {b}'
    if key == 'response_language':
        def majority(text, alphabet):
            letters = sum(c.isalpha() for c in text)
            return letters > 0 and len(re.findall(alphabet, text)) > letters / 2
        return majority(first, '[а-яА-ЯёЁ]') and majority(second, '[a-zA-Z]'), 'кириллица / латиница'
    if key == 'answer_format':
        a, b = len(LIST_ITEM.findall(first)), len(LIST_ITEM.findall(second))
        return a == 0 and b >= 2, f'маркеров списка {a} / {b}'
    if key == 'examples':
        a, b = bool(EXAMPLE.search(first)), bool(EXAMPLE.search(second))
        return not a and b, f'маркер примера {int(a)} / {int(b)}'
    if key == 'address':
        def forms(text):
            return set(re.findall(r'\b(?:ты|вы)\b', text.casefold()))
        return forms(first) == {'ты'} and forms(second) == {'вы'}, 'местоимения ты / вы'
    return None, 'оцените различие по смыслу'


def approve(gate, key, value):
    # This gate belongs to a synthetic database created below.
    pid, _ = gate.propose(key, value, 'general')
    if gate.decide(pid, True)['status'] != 'approved':
        raise RuntimeError('Не удалось установить тестовое предпочтение.')


class SyntheticFact:
    """Hold retrieval fixed to isolate answer generation."""
    def context(self, scope, text):
        return [{'kind': 'fact', 'record_key': 'проект', 'scope': scope, 'value': 'Маяк'}]


def run(show_all=False):
    print(f'{MODEL} · 7 пар и 1 проверка факта · временные базы, пустая история')
    passed = checked = 0
    with TemporaryDirectory() as tmp:
        for index, (key, a, b, text) in enumerate(PAIRS, 1):
            db = Path(tmp) / (key + '.db')
            gate, store = MemoryGate(db), ChatStore(db)
            print(f'\n{index}. {STYLE[key]} · {describe(a)} / {describe(b)}', flush=True)
            if key == 'tone':
                approve(gate, 'address', 'formal')
                print('В обоих ответах задано обращение на «вы».')
            answers = []
            for value in (a, b):
                approve(gate, key, value)
                _, answer = model_reply(gate, Conversation(store), 'general', text)
                answers.append(answer)
            ok, note = check_pair(key, *answers)
            if ok is not None:
                checked += 1
                passed += int(ok)
            print(('Вручную' if ok is None else 'OK' if ok else 'Проверить') + ' · ' + note)
            if show_all or not ok:
                print(text)
                for value, answer in zip((a, b), answers):
                    print(f'[{describe(value)}] {answer}')
        print('\n8. Чтение факта при включённых примерах', flush=True)
        db = Path(tmp) / 'fact.db'
        gate = MemoryGate(db)
        approve(gate, 'examples', 'on')
        _, answer = model_reply(gate, Conversation(ChatStore(db)), 'general',
                                'Как называется мой проект?', SyntheticFact())
        print('Ожидается только название «Маяк» или короткая фраза с ним.')
        print('Ответ:', answer)
    print(f'\nНаблюдаемые признаки в парах: {passed}/{checked}. Тон, уровень и ответ по записи оцените вручную.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true', help='показывать все ответы')
    try:
        run(parser.parse_args().show)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'Проверка прервана ({type(exc).__name__}). Проверьте локальную Ollama и модель {MODEL}.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

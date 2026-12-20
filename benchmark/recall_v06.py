"""Small reproducible probe. Run from project root with python -m benchmark.recall_v06."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.mrg_core import MemoryGate
from app.record_memory import RecordGate
from app.record_retrieval import RecordRetrieval, THRESHOLD, MODEL

# Exactly one relevant record per positive query. No access to chat.py or user DB.
RECORDS = [
    ('fact', 'транспорт', 'Езжу на работу на велосипеде'),
    ('fact', 'питание', 'Придерживаюсь вегетарианского рациона'),
    ('plan', 'поездка', 'Забронировать гостиницу в Казани'),
    ('plan', 'учёба', 'Подготовить презентацию для защиты курсовой работы'),
    ('fact', 'увлечение', 'По выходным играю в шахматы'),
]
CASES = [
    ('транспорт', 'Какой транспорт я использую?'),
    ('поездка', 'Где забронировать гостиницу?'),
    ('учёба', 'Как идёт подготовка к защите курсовой?'),
    ('питание', 'Нужно ли исключить мясо из моего меню?'),
    ('увлечение', 'Какая настольная игра мне нравится?'),
    ('поездка', 'В каком городе мне нужен отель?'),
    ('транспорт', 'Как я добираюсь до офиса?'),
    ('учёба', 'К какому выступлению в университете мне надо сделать слайды?'),
    (None, 'Как устроен компас?'),
    (None, 'Какая столица Аргентины?'),
    (None, 'Почему небо голубое?'),
    (None, 'Сколько минут в часе?'),
]


def run(gate, mode):
    engine = RecordRetrieval(gate)
    engine.configure(mode)
    hits = first = false_positives = 0
    positive = sum(key is not None for key, _ in CASES)
    print(f'\n{mode}', flush=True)
    for n, (expected, query) in enumerate(CASES, 1):
        start = perf_counter()
        keys = [r['record_key'] for r in engine.context('general', query)]
        if mode == 'hybrid' and engine.best is None:
            print('Замер hybrid прерван. Проверьте ollama list и запуск Ollama.')
            return False
        elapsed = perf_counter() - start
        if expected is None:
            false_positives += bool(keys)
        else:
            hits += expected in keys
            first += expected in keys[:1]
        sim = '' if engine.best is None else f' max_cos={engine.best:.3f}'
        print(f'{n:02d} expected={expected or "-"} got={",".join(keys) or "-"}'
              f'{sim} {elapsed:.3f}s', flush=True)
    print(f'{mode} Hit@1={first}/{positive} Hit@3={hits}/{positive} '
          f'false_recall={false_positives}/{len(CASES)-positive}')
    return True


def main():
    print(f'Синтетические данные, {MODEL}, порог {THRESHOLD}. Без рабочей базы.')
    with TemporaryDirectory() as tmp:
        gate = RecordGate(MemoryGate(Path(tmp) / 'probe.db'))
        for kind, key, value in RECORDS:
            token, _ = gate.propose(kind, key, 'general', value)
            gate.decide(token, True)
        run(gate, 'lexical')
        return 0 if run(gate, 'hybrid') else 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Optional local retrieval over a snapshot of approved MRG records."""
import json
import math
from http.client import HTTPConnection, HTTPException

from app.record_intent import classify
from app.plan_lookup import matching_record, mention_subject, status_subject

MODEL = 'bge-m3:latest'
THRESHOLD = 0.55
GUARDED_THRESHOLD = 0.50
MAX_ROWS = 64
MAX_BYTES = 2 * 1024 * 1024


def embed(texts):
    # A direct connection ignores HTTP proxy settings and never follows redirects.
    conn = HTTPConnection('127.0.0.1', 11434, timeout=30)
    try:
        body = json.dumps({'model': MODEL, 'input': texts, 'truncate': False},
                          ensure_ascii=False).encode('utf-8')
        conn.request('POST', '/api/embed', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'HTTP {response.status}')
        raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError('oversized response')
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError('invalid response')
        return data.get('embeddings')
    finally:
        conn.close()


def normalized(batch, count):
    if not isinstance(batch, list) or len(batch) != count:
        raise ValueError('wrong vector count')
    result = []
    for vector in batch:
        if not isinstance(vector, list) or not 1 <= len(vector) <= 4096:
            raise ValueError('invalid vector')
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
            raise ValueError('invalid component')
        norm = math.hypot(*vector)
        if not norm or not math.isfinite(norm):
            raise ValueError('invalid norm')
        result.append(tuple(x / norm for x in vector))
    return result


def identity(row):
    return row['kind'], row['record_key'], row['scope'], row['version']


class RecordRetrieval:
    def __init__(self, gate, notify=print, confirm=None):
        self.confirm = confirm
        self.gate = gate
        self.notify = notify
        self.decision = ''
        self.configure('lexical')

    def configure(self, mode):
        if mode not in ('lexical', 'hybrid', 'guarded'):
            raise ValueError('Режимы поиска памяти: lexical, hybrid, guarded')
        self.mode = mode
        self.clear()

    def clear(self):
        self.cache = {}
        self.reasons = {}
        self.best = None

    def _similarities(self, rows, query):
        keys = [identity(r) for r in rows]
        missing = [r for k, r in zip(keys, rows) if k not in self.cache]
        inputs = [query] + [r['record_key'].replace('_', ' ') + ' — ' + r['value']
                            for r in missing]
        q, *vectors = normalized(embed(inputs), len(inputs))
        new = {identity(r): v for r, v in zip(missing, vectors)}
        current = {k: self.cache[k] if k in self.cache else new[k] for k in keys}
        scores = [math.fsum(a*b for a, b in zip(q, v, strict=True))
                  for v in current.values()]
        self.cache = current
        return scores

    @property
    def threshold(self):
        return GUARDED_THRESHOLD if self.mode == 'guarded' else THRESHOLD

    def _allow(self, query, preview):
        code = classify(query)
        self.decision = {'P':'P — личный вопрос', 'G':'G — общий вопрос'}.get(code, 'нет решения модели')
        if code == 'P':
            if preview:
                self.notify('P — для ответа нужны личные сведения.')
            return True
        if code == 'G':
            if preview:
                self.notify('G — общий вопрос. Подбор записей пропущен.')
            return False
        if code == 'U':
            allowed = self.confirm is not None and self.confirm() is True
            self.decision = 'U — ' + ('подбор разрешён' if allowed else 'нет согласия')
            return allowed
        self.notify('Нет корректного решения Qwen. Факты и планы пропущены.')
        return False

    def context(self, scope, query, *, preview=False):
        self.reasons = {}
        self.best = None
        self.decision = 'без классификатора'
        guarded = self.mode == 'guarded'
        if not query.strip() or (guarded and not self._allow(query, preview)):
            return []
        rows = self.gate.candidates(scope)
        if not rows:
            self.clear()
            return []
        # Status and mention lookups both respect the permission gate above.
        # Ambiguity must not trigger a semantic guess about a different plan.
        status = status_subject(query)
        subject = status or mention_subject(query)
        if subject is not None:
            if guarded and len(rows) > MAX_ROWS:
                self.notify(f'Больше {MAX_ROWS} записей. Подбор в guarded пропущен.')
                return []
            row = matching_record(rows, subject, plans_only=status is not None)
            if row is None:
                self.decision += ' · нет однозначного совпадения по ключу'
                return []
            reason = 'точный ключ' if subject == row['record_key'] else 'форма ключа'
            if status:
                reason += f", статус = {row['status']}"
            self.reasons[identity(row)] = reason
            return self.gate.pack([row])
        sem = None
        if guarded or self.mode == 'hybrid':
            if len(rows) > MAX_ROWS:
                self.clear()
                if guarded:
                    self.notify(f'Больше {MAX_ROWS} записей. Подбор в guarded пропущен.')
                    return []
                self.notify(f'Больше {MAX_ROWS} записей. Этот запрос обработан по словам.')
            else:
                try:
                    sem = self._similarities(rows, query)
                except (OSError, HTTPException, ValueError, OverflowError, RecursionError):
                    if guarded:
                        self.clear()
                        self.notify('Ошибка BGE-M3. Записи пропущены, режим guarded сохранён.')
                        return []
                    self.configure('lexical')
                    self.notify('BGE-M3 недоступна или ответ некорректен. Поиск по словам. '
                                'Для повтора введите /retrieval hybrid.')
                # The local model can take seconds to load. Recheck after the request.
                current = self.gate.candidates(scope)
                if rows != current:
                    rows, sem = current, None
                    self.clear()
                    if guarded:
                        self.notify('Записи изменились. Подбор пропущен, повторите запрос.')
                        return []
                    self.notify('Записи изменились. Поиск по словам в новой версии памяти.')

        lexical = self.gate.lexical_scores(rows, query)
        order = sorted(range(len(rows)), key=lambda i: -lexical[i])
        order = [i for i in order if lexical[i]]
        if sem is not None:
            winner = max(range(len(rows)), key=lambda i: (sem[i], lexical[i]))
            self.best = sem[winner]
            # Permit just one extra record inferred from similarity alone.
            if self.best >= self.threshold and not lexical[winner]:
                order.append(winner)
            # Retain the lexical order except for ties.
            order.sort(key=lambda i: (-lexical[i], -sem[i]))
        if guarded:
            order = order[:1]
        result = self.gate.pack([rows[i] for i in order])
        included = {identity(r) for r in result}
        for i in order:
            if identity(rows[i]) not in included:
                continue
            reason = f'по словам = {lexical[i]}'
            if sem is not None:
                reason += f', cos = {sem[i]:.3f}'
            self.reasons[identity(rows[i])] = reason
        return result

    def command(self, scope, user, private):
        if private:
            self.notify('В приватном чате поиск по записям отключён.')
            return
        cmd, *rest = user.split(maxsplit=1)
        if cmd.lower() == '/retrieval':
            if rest:
                try:
                    self.configure(rest[0].lower())
                except ValueError as exc:
                    self.notify(str(exc))
                    return
            self.notify('Режим подбора записей: ' + self.mode)
            if self.mode == 'guarded':
                self.notify('Qwen проверяет каждый вопрос, BGE-M3 подбирает до одной записи. '
                            'Для неопределённых вопросов потребуется ДА. История чата доступна.')
            if self.mode == 'hybrid':
                self.notify('Запросы и доступные записи обрабатывает локальная BGE-M3.')
            return
        if not rest or len(rest[0]) > 6000:
            self.notify('Использование: /recall текст до 6000 символов')
            return
        result = self.context(scope, rest[0], preview=True)
        if self.best is not None:
            self.notify(f'BGE-M3: лучший cos = {self.best:.3f}, порог = {self.threshold:.2f}')
        if not result:
            self.notify('Подходящих записей нет.')
        for r in result:
            self.notify(f"{r['kind']}/{r['record_key']} [{r['scope']} v{r['version']}] "
                        f"({self.reasons[identity(r)]})")

"""Read-only questions about one plan or a previous mention. Never infer completion from a due date."""
import re

from app.record_memory import KEY

# Only short, complete questions about the user's own plan. Do not apply a
# general stemmer to all chat text or silently choose the nearest plan.
_SUBJECT = r'[«"]?([a-zа-яё][a-zа-яё0-9_-]{0,47})[»"]?(?: работ(?:а|ы|е|у|ой))?'
_PATTERNS = [
    re.compile(r'(?:какой|каков) статус (?:у )?(?:моей|моего|моих|моего плана|плана) ' + _SUBJECT),
    re.compile(r'что я (?:за)?планировал[а]? (?:сделать )?(?:для|по|на) ' + _SUBJECT
               + r',? и (?:выполнил|сделал|завершил)[а]? ли я (?:это|его|её|ее)'),
    re.compile(r'(?:выполнил|сделал|завершил)[а]? ли я (?:свой план |план |свою )?' + _SUBJECT),
]
_LABELS = {'done': 'отмечен как выполненный',
           'planned': 'запланирован, выполнение не отмечено',
           'cancelled': 'отменён'}


def status_subject(text):
    question = ' '.join(text.casefold().split()).rstrip('?.!')
    for pattern in _PATTERNS:
        match = pattern.fullmatch(question)
        if match:
            return match.group(1)
    return None


_MENTION = re.compile(
    r'(?:(?:рассказывал|говорил|писал|упоминал)а? ли я|я (?:уже )?(?:рассказывал|говорил|писал|упоминал)а?)'
    r'(?: тебе| вам)?(?: раньше| уже)? (?:о |об |про )?(?:моей |своей |мою |свою )?' + _SUBJECT
)


def mention_subject(text):
    question = ' '.join(text.casefold().split())
    if not (' ли я ' in question or question.endswith('?')):
        return None
    match = _MENTION.fullmatch(question.rstrip('?.!'))
    return match[1] if match else None


def subject_keys(subject):
    keys = {subject}
    if re.fullmatch(r'[а-яё]{4,}(?:ой|ую|ей|юю)', subject):
        stem, ending = subject[:-2], subject[-2:]
        keys.add(stem + ('ая' if ending in ('ой', 'ую') else 'яя'))
    return keys


def matching_record(rows, subject, *, plans_only=False):
    """Decline collisions between alternate forms, facts and plans."""
    keys = subject_keys(subject)
    matches = [r for r in rows if r['record_key'] in keys and (not plans_only or r['kind'] == 'plan')]
    return matches[0] if len(matches) == 1 else None


def mention_reply(subject, history, records):
    """Only a previous user message can establish that the user mentioned a topic."""
    keys = subject_keys(subject)
    previous = any(keys & subject_keys(word)
                   for m in history if m['role'] == 'user'
                   for word in re.findall(r'[\w-]+', m['content'].casefold()))
    if previous:
        evidence = 'Да, вы упоминали эту тему в недавних сообщениях этого чата.'
    elif not history:
        evidence = 'В этом чате пока нет предыдущих сообщений.'
    else:
        evidence = 'По недавним сообщениям этого чата не удалось подтвердить упоминание.'
    if records:
        row = records[0]
        if row['kind'] == 'plan':
            evidence += ' В памяти есть план «' + row['record_key'] + '» — «' + row['value'] + '».'
        else:
            evidence += ' В памяти есть факт «' + row['record_key'] + '» — «' + row['value'] + '».'
    return evidence + ' Другие чаты я не проверял.'


def describe(plan):
    status = plan['status']
    due = f" Срок по записи — {plan['due']}." if plan.get('due') else ''
    return (f"План «{plan['record_key']}» [{plan['scope']} v{plan['version']}] — "
            f"«{plan['value']}». По сохранённой записи план {_LABELS[status]} ({status}).{due}")


def show(gate, scope, key):
    """Explicit command. Only exact keys, including inherited general plans."""
    if not KEY.fullmatch(key):
        return 'Укажите точный ключ плана. Посмотреть ключи можно через /records.'
    for r in gate.candidates(scope):
        if r['kind'] == 'plan' and r['record_key'] == key:
            return describe(r)
    return 'Доступный план с таким ключом не найден. Проверьте /scope и /records.'


def status_reply(retrieval, scope, question, private):
    """Return None outside the supported templates. Never guess a missing status."""
    if status_subject(question) is None:
        return None
    if private:
        return 'В приватном чате доступ к сохранённым планам отключён.'
    plans = retrieval.context(scope, question)
    if len(plans) == 1 and plans[0]['kind'] == 'plan':
        return describe(plans[0])
    return ('Не удалось подтвердить статус плана. Проверьте ключ через /records '
            'и введите /plan-show КЛЮЧ.')

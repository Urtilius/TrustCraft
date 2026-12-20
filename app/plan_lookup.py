"""Read-only, single-plan questions. Never infer completion from a due date."""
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


def matching_plan(rows, subject):
    """Match one effective plan, declining collisions even with literal keys."""
    keys = {subject}
    if re.fullmatch(r'[а-яё]{4,}(?:ой|ую|ей|юю)', subject):
        stem, ending = subject[:-2], subject[-2:]
        keys.add(stem + ('ая' if ending in ('ой', 'ую') else 'яя'))
    matches = [r for r in rows if r['kind'] == 'plan' and r['record_key'] in keys]
    return matches[0] if len(matches) == 1 else None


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

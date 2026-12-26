"""Small, deterministic shortcuts for the CLI. No model or storage access."""
import re

SCOPES = {'general': 'Общий', 'personal': 'Личный', 'work': 'Работа и учёба',
          'study:programming': 'Программирование', 'study:other': 'Другая учёба'}
ALIASES = {'общий': 'general', 'личный': 'personal', 'работа': 'work',
           'учёба': 'work', 'учеба': 'work', 'деловой': 'work'}
STYLE = {'response_length': 'Длина', 'answer_format': 'Формат', 'response_language': 'Язык',
         'address': 'Обращение', 'tone': 'Тон', 'explanation_level': 'Объяснения',
         'examples': 'Примеры'}
LABELS = {'short': 'кратко', 'detailed': 'подробно', 'plain': 'абзацы',
          'bullets': 'список', 'ru': 'русский', 'en': 'английский',
          'informal': 'на ты', 'formal': 'на вы', 'friendly': 'дружелюбно',
          'professional': 'по-деловому', 'beginner': 'с основ', 'advanced': 'для специалиста',
          'on': 'добавлять', 'off': 'только по просьбе',
          'planned': 'в планах', 'done': 'выполнено', 'cancelled': 'отменено'}
KEY = r'[a-zа-яё][a-zа-яё0-9_-]{0,47}'


def shortcut(text):
    """Only direct user input reaches this parser. Never return arbitrary commands."""
    m = re.fullmatch(r'запомни\s+план\s+(' + KEY + r')(?:\s+на\s+(\d{4}-\d\d-\d\d))?\s*:\s*(.+)', text, re.I)
    if m:
        return f"/plan {m[1].lower()} {m[2] or 'none'} {m[3]}"
    m = re.fullmatch(r'запомни[,:]?\s+(?:что )?(?:мой |моя |моё |мое )?(' + KEY + r')(?:\s*[:=—–]\s*|\s+-\s+)(.+)', text, re.I)
    if m:
        return f'/fact {m[1].lower()} {m[2]}'
    m = re.fullmatch(r'(?:запомни[,:]? (?:что )?)?(я (?:живу|переехала?) в [а-яёa-z-]+(?: [а-яёa-z-]+){0,2})[.!]?', text, re.I)
    if m:
        return '/fact город ' + m[1]
    return None


def describe(value):
    if value is None:
        return 'не задано'
    if isinstance(value, str):
        return LABELS.get(value, value)
    result = '«' + value['value'] + '»'
    if value.get('status'):
        result += ' · ' + LABELS[value['status']]
    if value.get('due'):
        result += ' · до ' + value['due']
    if value['archived']:
        result += ' · в архиве'
    return result


def preview(key, scope, value, report, output=None):
    if output is None:
        output = print
    output(f'{SCOPES[scope]} · {key} → {describe(value)}')
    if report['classification'] == 'duplicate':
        output('Такая запись уже есть. Новая версия не потребуется.')
    elif not report['changes']:
        output('Значение совпадает с общим. Отдельная запись перестанет наследовать изменения.')
    else:
        changes = report['changes']
        if changes[0]['before'] is not None:
            output('Было: ' + describe(changes[0]['before']))
        if scope == 'general':
            if len(changes) == len(SCOPES):
                output('Изменение затронет все области.')
            else:
                output('Изменится в областях: ' + ', '.join(SCOPES[c['context']] for c in changes))
    if isinstance(value, dict) and value['archived']:
        output('Запись скроется из подбора. История версий останется в базе.')


def show_memory(gate, records, scope, private):
    print('Память ·', SCOPES[scope])
    shown = False
    settings = gate.settings(scope)
    for key, name in STYLE.items():
        value = settings.get(key)
        if value is not None:
            print(f'  {name} — {describe(value)}')
            shown = True
    if private:
        print('В приватном чате доступны только настройки стиля.')
        return
    for row in records.candidates(scope):
        kind = 'Факт' if row['kind'] == 'fact' else 'План'
        print(f"  {kind} «{row['record_key']}» — {describe(row)} [{SCOPES[row['scope']]}]")
        shown = True
    if not shown:
        print('Пока нет записей.')
    print('«Запомни: напиток — чай» · Управление и версии — /help all.')


def explanation(retrieval, conversation, local, messages):
    source = 'Ответ приложения по шаблону' if local else 'Запрос к Qwen'
    history = len(messages) if local else sum(m['role'] != 'system' for m in messages[:-1])
    lines = [f'{source} · {SCOPES[conversation.scope]} · сообщений истории: {history}']
    if not local:
        lines.append('Стиль: ' + messages[1]['content'].split('\n', 1)[1])
    if conversation.private:
        lines.append('Факты и планы отключены.')
    else:
        lines.append(f'Подбор: {retrieval.mode} · {retrieval.decision}')
        for (kind, key, scope, version), why in retrieval.reasons.items():
            lines.append(f'  {kind}/{key} [{SCOPES[scope]} v{version}] · {why}')
        if not retrieval.reasons:
            lines.append('Записи не добавлены.')
    return '\n'.join(lines)

"""Explicit CLI control; model and search results never dispatch these commands."""
import json

from app.plan_lookup import show
from app.dialog import preview

COMMANDS = {'/fact','/plan','/plan-status','/plan-show','/records','/record-history','/record-restore','/record-archive'}


def run_record_command(gate, scope, user, private, *, input_fn=None, output=print):
    if private:
        output('Приватный режим: просмотр и изменение фактов и планов отключены.')
        return
    if input_fn is None:
        input_fn = input
    parts = user.split()
    cmd = parts[0].lower()
    try:
        if cmd == '/plan-show':
            output(show(gate, scope, parts[1]) if len(parts) == 2 else 'Формат: /plan-show КЛЮЧ')
            return
        if cmd == '/records' and len(parts)==1:
            output(json.dumps(gate.records(scope),ensure_ascii=False,indent=2))
            return
        if cmd == '/record-history' and len(parts)==3:
            output(json.dumps(gate.history(parts[1],parts[2],scope),ensure_ascii=False,indent=2))
            return
        if cmd == '/fact' and len(parts)>=3:
            token, report = gate.propose('fact',parts[1],scope,user.split(maxsplit=2)[2])
        elif cmd == '/plan' and len(parts)>=4:
            token, report = gate.propose('plan',parts[1],scope,user.split(maxsplit=3)[3],due=None if parts[2]=='none' else parts[2])
        elif cmd == '/plan-status' and len(parts)==3:
            token, report = gate.propose('plan',parts[1],scope,operation='status',status=parts[2])
        elif cmd == '/record-archive' and len(parts)==3:
            token, report = gate.propose(parts[1],parts[2],scope,operation='archive')
        elif cmd == '/record-restore' and len(parts)==4:
            token, report = gate.propose(parts[1],parts[2],scope,operation='restore',version=int(parts[3]))
        else:
            raise ValueError('Неверный формат команды. /help')
        kind = 'План' if report['kind']=='plan' else 'Факт'
        preview(f"{kind} «{report['key']}»", scope, report['candidate'], report, output)
        try:
            choice = input_fn('Для применения изменения напишите ДА (иначе отказ): ').strip()
        except (EOFError,KeyboardInterrupt):
            choice = ''
        result = gate.decide(token,choice=='ДА')
        output({'approved':'Сохранено.', 'rejected':'Отменено.', 'duplicate':'Без изменений.'}[result['status']])
    except ValueError as exc:
        output('MRG: изменение не применено: '+str(exc))

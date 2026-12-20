"""MRG extension for user-approved facts and plans, using stable record identities.

No network or LLM calls. Pending record proposals live only in RAM.
The existing preference tables are not modified by record updates.
"""
from __future__ import annotations

from datetime import date
import json
import re
from uuid import uuid4

from app.mrg_core import ALLOWED_SCOPES, MemoryGate, utc_now

KINDS = {'fact', 'plan'}
STATUSES = {'planned', 'done', 'cancelled'}
KEY = re.compile(r'[a-zа-яё][a-zа-яё0-9_-]{0,47}\Z')
MAX_VALUE = 400
MAX_RECORDS = 3
MAX_CONTEXT_CHARS = 2400


class RecordGate:
    def __init__(self, gate: MemoryGate):
        self.gate = gate
        self._pending = None
        with gate._connect() as con:
            con.executescript('''
                CREATE TABLE IF NOT EXISTS record_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK(kind IN ('fact','plan')),
                    record_key TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    active INTEGER NOT NULL CHECK(active IN (0,1)),
                    created_at TEXT NOT NULL,
                    replaced_at TEXT,
                    operation TEXT NOT NULL,
                    restored_from INTEGER,
                    UNIQUE(kind, record_key, scope, version)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_record
                ON record_versions(kind, record_key, scope) WHERE active=1;
            ''')

    @staticmethod
    def _identity(kind, key, scope):
        if kind not in KINDS or not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError('Тип fact/plan; ключ: 1–48 символов a-z, а-я, ё, 0-9, _, -, начинается с буквы.')
        if scope not in ALLOWED_SCOPES:
            raise ValueError('Недопустимый контекст.')

    @staticmethod
    def _payload(kind, value, due=None, status=None, archived=False):
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_VALUE or any(ord(c)<32 or ord(c)==127 for c in value):
            raise ValueError(f'Текст: 1–{MAX_VALUE} символов, одна строка без управляющих символов.')
        if kind == 'plan':
            if status not in STATUSES:
                raise ValueError('Статус: planned, done, cancelled.')
            if due is not None:
                try:
                    if not isinstance(due, str) or date.fromisoformat(due).isoformat() != due:
                        raise ValueError
                except (TypeError, ValueError):
                    raise ValueError('Срок: YYYY-MM-DD или none.') from None
        elif due is not None or status is not None:
            raise ValueError('Срок и статус применяются только к планам.')
        return {'value': value.strip(), 'due': due, 'status': status, 'archived': archived}

    @staticmethod
    def _rows(con):
        return {(r['kind'], r['record_key'], r['scope']): dict(r) for r in con.execute(
            'SELECT * FROM record_versions WHERE active=1')}

    @staticmethod
    def _decode(row):
        return json.loads(row['payload_json']) if row else None

    @staticmethod
    def _fingerprint(con, rows):
        # Active revision IDs detect A -> B -> A as well as value changes.
        records = tuple(sorted((k, r['id'], r['payload_json']) for k, r in rows.items()))
        prefs = tuple(tuple(r) for r in con.execute(
            'SELECT id, memory_key, scope, value FROM memory_rules WHERE active=1 ORDER BY id'))
        return records, prefs

    @classmethod
    def _effective(cls, rows, kind, key, scope):
        row = rows.get((kind,key,scope), rows.get((kind,key,'general')))
        return cls._decode(row)

    @classmethod
    def _report(cls, rows, ident, payload, operation, restored_from):
        kind,key,scope = ident
        before_exact = cls._decode(rows.get(ident))
        candidate = dict(rows)
        candidate[ident] = {'payload_json': json.dumps(payload, ensure_ascii=False)}
        changes = []
        for ctx in sorted(ALLOWED_SCOPES):
            before = cls._effective(rows,kind,key,ctx)
            after = cls._effective(candidate,kind,key,ctx)
            if before != after:
                changes.append({'context':ctx,'before':before,'after':after})
        other = {(k[0], k[1]) for k in rows if k[:2] != ident[:2]}
        warnings = []
        if before_exact is not None and before_exact != payload:
            warnings.append('Заменяется подтверждённая версия записи.')
        if scope == 'general' and changes:
            warnings.append('Изменение общего значения влияет на перечисленные контексты без локального исключения.')
        if scope != 'general' and before_exact is None and not changes:
            warnings.append('Создаётся отдельное правило контекста: будущие изменения general не будут наследоваться.')
        if payload['archived']:
            warnings.append('Архивирование скрывает запись из подбора контекста, но сохраняет все версии в SQLite.')
        return {
            'warnings':warnings,
            'kind':kind, 'key':key, 'scope':scope, 'operation':operation,
            'classification': ('duplicate' if before_exact == payload else
                               'new_record' if before_exact is None else 'replacement'),
            'old_exact':before_exact, 'candidate':payload, 'changes':changes,
            'restored_from':restored_from,
            'unrelated_records_unchanged': all(
                cls._effective(rows,k,n,c)==cls._effective(candidate,k,n,c)
                for k,n in other for c in ALLOWED_SCOPES),
            'preference_rules_unchanged': True,
        }

    def propose(self, kind, key, scope, value=None, *, due=None, operation='set', status=None, version=None):
        self._pending = None
        self._identity(kind,key,scope)
        ident = (kind,key,scope)
        with self.gate._connect() as con:
            con.execute('BEGIN')
            rows = self._rows(con)
            exact = self._decode(rows.get(ident))
            restored_from = None
            if operation == 'set':
                payload = self._payload(kind,value,due,'planned' if kind=='plan' else None)
                # Editing an existing plan does not silently reopen it.
                if kind=='plan' and exact and not exact['archived']:
                    payload['status'] = exact['status']
            elif operation == 'status':
                if kind!='plan' or not exact or exact['archived']:
                    raise ValueError('Нет активного плана с таким ключом именно в текущем контексте.')
                payload = self._payload(kind,exact['value'],exact['due'],status)
            elif operation == 'archive':
                if not exact:
                    raise ValueError('Нет записи с таким ключом именно в текущем контексте.')
                payload = dict(exact, archived=True)
            elif operation == 'restore':
                if type(version) is not int or version < 1:
                    raise ValueError('Укажите положительный номер версии.')
                row = con.execute('SELECT * FROM record_versions WHERE kind=? AND record_key=? AND scope=? AND version=?', (*ident,version)).fetchone()
                if row is None:
                    raise ValueError('Версия не найдена в текущем контексте.')
                old = self._decode(row)
                payload = self._payload(kind,old['value'],old['due'],old['status'],old['archived'])
                restored_from = version
            else:
                raise ValueError('Недопустимая операция.')
            report = self._report(rows,ident,payload,operation,restored_from)
            token = uuid4().hex
            self._pending = (token,ident,payload,operation,restored_from,self._fingerprint(con,rows))
        # Return a detached preview; callers cannot mutate the pending payload.
        return token, json.loads(json.dumps(report,ensure_ascii=False))

    def decide(self, token, approve):
        if self._pending is None or self._pending[0] != token:
            raise ValueError('Предложение отсутствует или уже обработано.')
        _,ident,payload,operation,restored_from,fingerprint = self._pending
        self._pending = None
        if approve is not True:
            return {'status':'rejected'}
        with self.gate._connect() as con:
            con.execute('BEGIN IMMEDIATE')
            rows = self._rows(con)
            if fingerprint != self._fingerprint(con,rows):
                raise ValueError('Память изменилась после проверки. Повторите предложение MRG.')
            report = self._report(rows,ident,payload,operation,restored_from)
            if report['classification']=='duplicate':
                return {'status':'duplicate', 'version':rows[ident]['version']}
            if not report['unrelated_records_unchanged']:
                raise ValueError('MRG: затронуты посторонние записи.')
            stamp = utc_now()
            ver = con.execute('SELECT COALESCE(MAX(version),0)+1 FROM record_versions WHERE kind=? AND record_key=? AND scope=?',ident).fetchone()[0]
            con.execute('UPDATE record_versions SET active=0,replaced_at=? WHERE kind=? AND record_key=? AND scope=? AND active=1',(stamp,*ident))
            con.execute('''INSERT INTO record_versions(kind,record_key,scope,payload_json,version,active,created_at,operation,restored_from)
                           VALUES(?,?,?,?,?,1,?,?,?)''',(*ident,json.dumps(payload,ensure_ascii=False),ver,stamp,operation,restored_from))
            return {'status':'approved','version':ver}

    @classmethod
    def _public(cls,row):
        return {k:row[k] for k in ('kind','record_key','scope','version','active','created_at','replaced_at','operation','restored_from')} | cls._decode(row)

    def history(self,kind,key,scope):
        self._identity(kind,key,scope)
        with self.gate._connect() as con:
            return [self._public(r) for r in con.execute('SELECT * FROM record_versions WHERE kind=? AND record_key=? AND scope=? ORDER BY version',(kind,key,scope))]

    def records(self,scope):
        if scope not in ALLOWED_SCOPES:
            raise ValueError('Недопустимый контекст.')
        with self.gate._connect() as con:
            rows = self._rows(con)
        selected = []
        for kind,key in sorted({k[:2] for k in rows}):
            row = rows.get((kind,key,scope),rows.get((kind,key,'general')))
            if row is not None:
                selected.append(self._public(row))
        return selected

    def candidates(self, scope):
        # Apply inheritance before filtering archives so a local tombstone masks general.
        return [r for r in self.records(scope) if not r['archived']]

    @staticmethod
    def lexical_scores(rows, query):
        def words(text):
            return set(re.findall(r'[^\W_]+', text.casefold()))
        q = words(query)
        scores = []
        for r in rows:
            keys = words(r['record_key'])
            overlap = q & {w for w in words(r['value']) if len(w) >= 4}
            scores.append(4 * len(q & keys) + len(overlap))
        return scores

    def context(self, scope, query):
        rows = self.candidates(scope)
        scores = self.lexical_scores(rows, query)
        # candidates() is already ordered by kind and key. Stable sort preserves ties.
        ranked = sorted(zip(scores, rows), key=lambda pair: -pair[0])
        return self.pack([r for score, r in ranked if score])

    @staticmethod
    def pack(ranked):
        result = []
        today = date.today()
        for r in ranked[:MAX_RECORDS]:
            data = {k:r[k] for k in ('kind','record_key','scope','value','due','status','version','created_at')}
            if r['kind']=='plan':
                data['overdue'] = bool(r['status']=='planned' and r['due'] and date.fromisoformat(r['due']) < today)
            candidate = result+[data]
            if len(json.dumps(candidate,ensure_ascii=False)) <= MAX_CONTEXT_CHARS:
                result = candidate
        return result

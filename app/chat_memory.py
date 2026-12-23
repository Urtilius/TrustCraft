"""Short-term conversation history. Private sessions never touch SQLite."""
from __future__ import annotations
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class ChatStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.db_path, timeout=10)
        try:
            con.row_factory = sqlite3.Row
            con.execute('PRAGMA foreign_keys=ON')
            with con:
                yield con
        finally:
            con.close()

    def _init_schema(self):
        with self._connect() as con:
            con.executescript('''
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages(session_id,id);
            ''')

            # Older sessions may have mixed scopes. Never infer one from their text.
            con.execute('BEGIN IMMEDIATE')
            if 'scope' not in {r['name'] for r in con.execute('PRAGMA table_info(chat_sessions)')}:
                con.execute('ALTER TABLE chat_sessions ADD COLUMN scope TEXT')

    def session_scope(self, sid):
        with self._connect() as con:
            row = con.execute('SELECT scope FROM chat_sessions WHERE id=?', (sid,)).fetchone()
            if row is None:
                raise ValueError('Сессия не найдена')
            return row['scope']

    def label_legacy(self, sid, scope):
        with self._connect() as con:
            con.execute('UPDATE chat_sessions SET scope=? WHERE id=? AND scope IS NULL', (scope, sid))

    def create_session(self, scope='general'):
        sid = uuid4().hex
        stamp = now()
        with self._connect() as con:
            con.execute('INSERT INTO chat_sessions(id,created_at,updated_at,scope) VALUES(?,?,?,?)', (sid,stamp,stamp,scope))
        return sid

    def append(self, sid, role, content):
        if role not in ('user','assistant') or not isinstance(content,str) or not content.strip():
            raise ValueError('Некорректное сообщение')
        if len(content) > 30000:
            raise ValueError('Сообщение превышает ограничение 30000 символов')
        with self._connect() as con:
            cur = con.execute('UPDATE chat_sessions SET updated_at=? WHERE id=?', (now(),sid))
            if cur.rowcount != 1:
                raise ValueError('Сессия не найдена')
            con.execute('INSERT INTO chat_messages(session_id,role,content,created_at) VALUES(?,?,?,?)', (sid,role,content,now()))

    def history(self,sid,limit=None):
        with self._connect() as con:
            if limit is None:
                rows=con.execute('SELECT role,content FROM chat_messages WHERE session_id=? ORDER BY id',(sid,)).fetchall()
            else:
                rows=con.execute('SELECT role,content FROM (SELECT id,role,content FROM chat_messages WHERE session_id=? ORDER BY id DESC LIMIT ?) ORDER BY id',(sid,limit)).fetchall()
        return [dict(r) for r in rows]

    def sessions(self):
        with self._connect() as con:
            rows=con.execute('SELECT s.id,s.scope,s.created_at,s.updated_at,COUNT(m.id) AS message_count FROM chat_sessions s LEFT JOIN chat_messages m ON m.session_id=s.id GROUP BY s.id ORDER BY s.updated_at DESC,s.id DESC').fetchall()
        return [dict(r) for r in rows]

    def has_session(self,sid):
        with self._connect() as con:
            return con.execute('SELECT 1 FROM chat_sessions WHERE id=?',(sid,)).fetchone() is not None

    def delete_session(self,sid):
        with self._connect() as con:
            return con.execute('DELETE FROM chat_sessions WHERE id=?',(sid,)).rowcount == 1


class Conversation:
    """Session state. No persistence on private path, including assistant answers."""
    def __init__(self,store,private=False,sid=None,scope='general'):
        self.scope=scope
        self.store=store
        self.private=private
        if private:
            if sid is not None:
                raise ValueError('Приватная сессия не может ссылаться на БД')
            self.id=None
            self._private_history=[]
        else:
            self.id=sid if sid is not None else store.create_session(scope)
            if sid is not None:
                self.scope=store.session_scope(sid)
                if self.scope is None:
                    raise ValueError('У этой сессии нет области.')
            self._private_history=None

    def history(self,limit=None):
        if self.private:
            return [dict(x) for x in (self._private_history if limit is None else self._private_history[-limit:])]
        return self.store.history(self.id,limit=limit)

    def append(self,role,content):
        if self.private:
            if role not in ('user','assistant') or not content.strip() or len(content)>30000:
                raise ValueError('Некорректное сообщение')
            self._private_history.append({'role':role,'content':content})
        else:
            self.store.append(self.id,role,content)

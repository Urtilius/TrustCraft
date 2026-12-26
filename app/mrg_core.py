"""Deterministic, offline Memory Regression Gate (MRG) core.

No LLM output is executed. No filesystem access outside the configured DB path.
All proposals must be confirmed before changing active long-term memory.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED_VALUES = {
    "response_length": {"short", "detailed"},
    "response_language": {"ru", "en"},
    "answer_format": {"plain", "bullets"},
    "address": {"informal", "formal"},
    "tone": {"friendly", "professional"},
    "explanation_level": {"beginner", "advanced"},
    "examples": {"on", "off"},
}
ALLOWED_KEYS = set(ALLOWED_VALUES)
ALLOWED_SCOPES = {"general", "study:programming", "study:other", "work", "personal"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryGate:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        """Commit or rollback, then ALWAYS close the SQLite handle.

        `with sqlite3.connect(...)` does not close the connection on exit.
        This matters on Windows, where an open DB cannot be removed.
        """
        con = sqlite3.connect(self.db_path, timeout=10)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            with con:
                yield con
        finally:
            con.close()

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS memory_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT NOT NULL,
                scope TEXT NOT NULL,
                value TEXT NOT NULL,
                version INTEGER NOT NULL,
                active INTEGER NOT NULL CHECK(active IN (0,1)),
                created_at TEXT NOT NULL,
                replaced_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_rule
                ON memory_rules(memory_key, scope) WHERE active = 1;
            CREATE TABLE IF NOT EXISTS proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT NOT NULL,
                scope TEXT NOT NULL,
                value TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
                report_json TEXT NOT NULL,
                fingerprint_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                decided_at TEXT
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                proposal_id INTEGER,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """)

    @staticmethod
    def _validate(key: str, value: str, scope: str) -> None:
        if key not in ALLOWED_KEYS:
            raise ValueError(f"Недопустимый ключ: {key}. Допустимы: {sorted(ALLOWED_KEYS)}")
        if value not in ALLOWED_VALUES[key]:
            raise ValueError(f"Недопустимое значение для {key}: {value}. Допустимы: {sorted(ALLOWED_VALUES[key])}")
        if scope not in ALLOWED_SCOPES:
            raise ValueError(f"Недопустимый контекст: {scope}. Допустимы: {sorted(ALLOWED_SCOPES)}")

    @staticmethod
    def _active(con: sqlite3.Connection) -> dict[tuple[str, str], str]:
        rows = con.execute("SELECT memory_key, scope, value FROM memory_rules WHERE active=1").fetchall()
        return {(r["memory_key"], r["scope"]): r["value"] for r in rows}

    @staticmethod
    def _effective(rules: dict[tuple[str, str], str], key: str, scope: str) -> str | None:
        return rules.get((key, scope), rules.get((key, "general")))

    @staticmethod
    def _regression_report(rules: dict[tuple[str, str], str], key: str, scope: str, value: str) -> dict[str, Any]:
        candidate = dict(rules)
        existing = rules.get((key, scope))
        candidate[(key, scope)] = value
        changes = []
        for context in sorted(ALLOWED_SCOPES):
            before = MemoryGate._effective(rules, key, context)
            after = MemoryGate._effective(candidate, key, context)
            if before != after:
                changes.append({"context": context, "before": before, "after": after})
        # Exact-context addition is a targeted exception. General updates can affect
        # all contexts not already protected by a more specific rule.
        kind = "new_rule" if existing is None else ("duplicate" if existing == value else "replacement")
        warnings = []
        if kind == "replacement":
            warnings.append("Заменяется ранее подтверждённое правило; потребуется явное подтверждение.")
        if scope == "general" and changes:
            warnings.append("Изменение общего правила затрагивает все перечисленные контексты.")
        return {"classification": kind, "old_value": existing, "changes": changes, "warnings": warnings,
                "unrelated_rules_unchanged": all(
                    MemoryGate._effective(rules, k, ctx) == MemoryGate._effective(candidate, k, ctx)
                    for k in ALLOWED_KEYS if k != key for ctx in ALLOWED_SCOPES
                )}

    def propose(self, key: str, value: str, scope: str = "general") -> tuple[int, dict[str, Any]]:
        self._validate(key, value, scope)
        with self._connect() as con:
            rules = self._active(con)
            report = self._regression_report(rules, key, scope, value)
            fingerprint = {f"{k}|{s}": v for (k, s), v in sorted(rules.items())}
            cur = con.execute(
                "INSERT INTO proposals(memory_key,scope,value,status,report_json,fingerprint_json,created_at) "
                "VALUES (?,?,?,'pending',?,?,?)",
                (key, scope, value, json.dumps(report, ensure_ascii=False),
                 json.dumps(fingerprint, ensure_ascii=False), utc_now()),
            )
            proposal_id = int(cur.lastrowid)
            con.execute("INSERT INTO audit_log(event,proposal_id,details_json,created_at) VALUES(?,?,?,?)",
                        ("propose", proposal_id, json.dumps(report, ensure_ascii=False), utc_now()))
        return proposal_id, report

    def decide(self, proposal_id: int, approve: bool) -> dict[str, Any]:
        if type(approve) is not bool:
            raise TypeError("Решение MRG должно быть True или False")
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            p = con.execute("SELECT * FROM proposals WHERE id=?", (proposal_id,)).fetchone()
            if p is None:
                raise ValueError(f"Предложение {proposal_id} не найдено")
            if p["status"] != "pending":
                raise ValueError(f"Предложение {proposal_id} уже обработано: {p['status']}")
            original = json.loads(p["fingerprint_json"])
            current = {f"{k}|{s}": v for (k, s), v in sorted(self._active(con).items())}
            if original != current:
                raise ValueError("Память изменилась после проверки. Создайте новое предложение для повторной проверки MRG.")
            now = utc_now()
            status = "approved" if approve else "rejected"
            if approve:
                existing = con.execute(
                    "SELECT id, value, version FROM memory_rules WHERE memory_key=? AND scope=? AND active=1",
                    (p["memory_key"], p["scope"]),
                ).fetchone()
                if existing is None or existing["value"] != p["value"]:
                    version_row = con.execute(
                        "SELECT MAX(version) FROM memory_rules WHERE memory_key=? AND scope=?",
                        (p["memory_key"], p["scope"]),
                    ).fetchone()
                    next_version = (version_row[0] or 0) + 1
                    con.execute("UPDATE memory_rules SET active=0, replaced_at=? WHERE memory_key=? AND scope=? AND active=1",
                                (now, p["memory_key"], p["scope"]))
                    con.execute(
                        "INSERT INTO memory_rules(memory_key,scope,value,version,active,created_at) VALUES(?,?,?,?,1,?)",
                        (p["memory_key"], p["scope"], p["value"], next_version, now),
                    )
            con.execute("UPDATE proposals SET status=?, decided_at=? WHERE id=?", (status, now, proposal_id))
            con.execute("INSERT INTO audit_log(event,proposal_id,details_json,created_at) VALUES(?,?,?,?)",
                        (status, proposal_id, p["report_json"], now))
            return {"proposal_id": proposal_id, "status": status,
                    "classification": json.loads(p["report_json"])["classification"]}

    def resolve(self, key: str, scope: str = "general") -> str | None:
        if key not in ALLOWED_KEYS or scope not in ALLOWED_SCOPES:
            raise ValueError("Недопустимый ключ или контекст")
        with self._connect() as con:
            return self._effective(self._active(con), key, scope)

    def settings(self, scope: str) -> dict[str, str]:
        """Resolve the whole style from one snapshot of active rules."""
        if scope not in ALLOWED_SCOPES:
            raise ValueError("Недопустимый контекст")
        with self._connect() as con:
            rules = self._active(con)
        return {key: value for key in sorted(ALLOWED_KEYS)
                if (value := self._effective(rules, key, scope)) is not None}

    def active(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT memory_key, scope, value, version, created_at FROM memory_rules "
                               "WHERE active=1 ORDER BY memory_key, scope").fetchall()
            return [dict(r) for r in rows]

    def history(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT memory_key,scope,value,version,active,created_at,replaced_at "
                               "FROM memory_rules ORDER BY id").fetchall()
            return [dict(r) for r in rows]

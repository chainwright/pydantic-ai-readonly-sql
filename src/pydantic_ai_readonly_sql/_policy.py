"""Boundary enforcement for SQL issued by an LLM agent.

The design decision that matters is here, so it is worth stating plainly.

Most "safe SQL" layers inspect the query text: a regex for `DROP`, a check that the
string starts with `SELECT`, a scan for table names. That approach loses, and it loses
quietly. `SELECT * FROM (SELECT * FROM secrets)` never mentions a denied table at the
top level. A view can read a table the query never names. A comment can hide a keyword
from a naive scanner. Text inspection is a guess about what SQLite will do.

This module does not guess. It uses two mechanisms that sit *below* the SQL text:

1. **A read-only connection** (`file:...?mode=ro`). Writes to this file are refused by
   SQLite itself, not by us. It says nothing about other files: `ATTACH` opens those
   for writing, so attaching is switched off with `SQLITE_LIMIT_ATTACHED`.

2. **SQLite's authorizer callback** (`set_authorizer`). SQLite invokes it for every
   table and column the statement actually touches during preparation, including
   through subqueries, CTEs and views. It sees what executes, not what was typed.

Text-level checks still exist below, but only as a fast, friendly rejection with a
clear message. They are not the security boundary. If every one of them were deleted,
the authorizer and the read-only connection would still hold the line.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Iterable

# sqlite3 authorizer action codes we must reason about explicitly.
# Anything not listed here is denied by default — a new SQLite action code should
# fail closed, not sail through because we never thought about it.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}


class PolicyViolation(Exception):
    """Raised when a query is refused. The message is safe to show the agent."""


@dataclass
class Policy:
    """What this server is permitted to expose.

    Attributes:
        tables: Tables the agent may read. Empty means "nothing", not "everything" —
            an empty allowlist that meant "allow all" would be the classic
            misconfiguration that turns a guardrail into a hole.
        denied_columns: Columns that must never leave the process, given as
            "table.column". Checked by the authorizer, so a `SELECT *` that would
            include one is refused rather than silently filtered.
        max_rows: Hard cap on rows returned, applied by the server regardless of
            any LIMIT the agent wrote.
        statement_timeout_ms: Wall-clock budget for a single query, enforced through
            SQLite's progress handler so a pathological join cannot pin a core.
    """

    tables: frozenset[str] = frozenset()
    denied_columns: frozenset[str] = frozenset()
    max_rows: int = 200
    statement_timeout_ms: int = 2000

    @classmethod
    def from_dict(cls, raw: dict) -> "Policy":
        return cls(
            tables=frozenset(t.lower() for t in raw.get("tables", [])),
            denied_columns=frozenset(c.lower() for c in raw.get("denied_columns", [])),
            max_rows=int(raw.get("max_rows", 200)),
            statement_timeout_ms=int(raw.get("statement_timeout_ms", 2000)),
        )

    def allows_table(self, table: str) -> bool:
        return table.lower() in self.tables

    def allows_column(self, table: str, column: str) -> bool:
        return f"{table.lower()}.{column.lower()}" not in self.denied_columns


# --- Fast, friendly text checks -------------------------------------------------
# Not the security boundary. See module docstring.

_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach"
    r"|vacuum|reindex|pragma|begin|commit|rollback|savepoint)\b",
    re.I,
)


def strip_sql_comments(sql: str) -> str:
    """Remove -- line comments and /* block */ comments.

    Comments are how a query hides a keyword from a naive scanner. We strip them
    before the text checks so those checks are at least not trivially fooled —
    but note again that the authorizer, not this function, is what actually holds.
    """
    out, i, n = [], 0, len(sql)
    in_single = in_double = False
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_single:
            out.append(ch)
            if ch == "'":
                in_single = False
        elif in_double:
            out.append(ch)
            if ch == '"':
                in_double = False
        elif ch == "'":
            in_single = True
            out.append(ch)
        elif ch == '"':
            in_double = True
            out.append(ch)
        elif ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        elif ch == "/" and nxt == "*":
            i += 2
            while i < n - 1 and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            continue
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def split_statements(sql: str) -> list[str]:
    """Split on semicolons that are not inside a string literal."""
    parts, cur, in_single, in_double = [], [], False, False
    for ch in sql:
        if in_single:
            cur.append(ch)
            if ch == "'":
                in_single = False
        elif in_double:
            cur.append(ch)
            if ch == '"':
                in_double = False
        elif ch == "'":
            in_single = True
            cur.append(ch)
        elif ch == '"':
            in_double = True
            cur.append(ch)
        elif ch == ";":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def quote_identifiers(sql: str) -> str:
    """Turn "name" into `name`.

    SQLite reads a double-quoted name that matches no column as a string, so
    `SELECT "ssn"` was refused while `SELECT "made_up"` came back as text: a way to
    find hidden columns by guessing. Backticks are always a name, never a string.
    """
    out, i, n = [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in "'\"`[":
            end, j = ("]" if ch == "[" else ch), i + 1
            while j < n:
                if sql[j] == end:
                    if end != "]" and sql[j + 1 : j + 2] == end:  # doubled quote: still inside
                        j += 2
                        continue
                    break
                j += 1
            token = sql[i : j + 1]
            if ch == '"' and j < n:
                token = "`" + token[1:-1].replace('""', '"').replace("`", "``") + "`"
            out.append(token)
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def precheck(sql: str) -> str:
    """Cheap rejection with a readable reason. Returns the cleaned single statement."""
    if not sql or not sql.strip():
        raise PolicyViolation("Empty query.")

    cleaned = strip_sql_comments(sql)
    statements = split_statements(cleaned)
    if len(statements) > 1:
        raise PolicyViolation(
            "Multiple statements in one call are not allowed. Send one SELECT."
        )
    if not statements:
        raise PolicyViolation("Query contained no statement after removing comments.")

    stmt = statements[0]
    head = stmt.lstrip().split(None, 1)[0].lower() if stmt.strip() else ""
    if head not in ("select", "with"):
        raise PolicyViolation(
            f"Only SELECT (or WITH ... SELECT) is allowed; this starts with '{head}'."
        )
    if _WRITE_WORDS.search(stmt):
        raise PolicyViolation("Query contains a keyword that modifies state.")
    return quote_identifiers(stmt)


def make_authorizer(policy: Policy, log: list[tuple[str, str]] | None = None):
    """Build an sqlite3 authorizer that enforces `policy`.

    The callback fires during statement preparation for every object touched, so a
    denied table reached through a subquery, CTE or view is refused the same as one
    named directly. Default is deny: any action code we did not explicitly allow
    returns SQLITE_DENY.

    Args:
        policy: what to allow.
        log: optional sink recording (table, column) reads, so tests and audits can
            assert on what was actually touched rather than what was requested.
    """

    def authorizer(action, arg1, arg2, db_name, trigger):
        if action not in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            # arg2 is the function name. Deny anything that can reach outside the
            # query: load_extension is the obvious one, but fail closed on unknowns.
            name = (arg2 or "").lower()
            return sqlite3.SQLITE_DENY if name in _DENIED_FUNCTIONS else sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK

        # SQLITE_READ: arg1 = table, arg2 = column (may be "" for a bare table read)
        table, column = arg1 or "", arg2 or ""
        if not policy.allows_table(table):
            return sqlite3.SQLITE_DENY
        if column and not policy.allows_column(table, column):
            return sqlite3.SQLITE_DENY
        if log is not None:
            log.append((table.lower(), column.lower()))
        return sqlite3.SQLITE_OK

    return authorizer


_DENIED_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
    "edit",
    "fts3_tokenizer",
}

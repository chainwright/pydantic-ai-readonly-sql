"""Query execution under policy.

Everything here assumes the policy module is the boundary. This module's job is to
open the connection in a mode that cannot write, attach the authorizer, cap rows and
time, and turn results into something an agent can read.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ._policy import Policy, PolicyViolation, make_authorizer, precheck


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list]
    truncated: bool
    elapsed_ms: int
    touched: list[tuple[str, str]]


class Guarded:
    """A read-only, policy-enforced handle on one SQLite file."""

    def __init__(self, db_path: str | Path, policy: Policy):
        self.db_path = str(db_path)
        self.policy = policy
        if not Path(self.db_path).exists():
            raise FileNotFoundError(f"No database at {self.db_path}")

    def _connect(self, log: list) -> sqlite3.Connection:
        # mode=ro covers this file only. SQL that gets as far as ATTACH could still write to another
        # file, so attaching is off twice: by this limit and by the authorizer.
        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        conn.set_authorizer(make_authorizer(self.policy, log))
        return conn

    def _install_timeout(self, conn: sqlite3.Connection, deadline: float) -> None:
        """Abort a runaway query.

        SQLite calls the progress handler every N virtual machine instructions;
        returning non-zero aborts. This is what stops a pathological join from
        holding a core for minutes — a real risk once an agent, not a human, is
        the one writing the SQL.
        """

        def handler():
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(handler, 10_000)

    def query(self, sql: str) -> QueryResult:
        stmt = precheck(sql)
        touched: list[tuple[str, str]] = []
        started = time.monotonic()
        deadline = started + self.policy.statement_timeout_ms / 1000.0

        conn = self._connect(touched)
        try:
            self._install_timeout(conn, deadline)
            cur = conn.execute(stmt)
            columns = [d[0] for d in cur.description] if cur.description else []
            # Fetch one more than the cap so we can honestly report truncation
            # instead of silently returning a partial answer as if it were whole.
            rows = cur.fetchmany(self.policy.max_rows + 1)
            truncated = len(rows) > self.policy.max_rows
            rows = rows[: self.policy.max_rows]
            return QueryResult(
                columns=columns,
                rows=[list(r) for r in rows],
                truncated=truncated,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                touched=sorted(set(touched)),
            )
        except sqlite3.OperationalError as e:
            raise self._sanitise(e) from e
        except sqlite3.DatabaseError as e:
            raise self._sanitise(e) from e
        finally:
            conn.close()

    def _sanitise(self, err: Exception) -> PolicyViolation:
        """Turn a raw SQLite error into a refusal that gives nothing away.

        Found by the fuzz harness, and worth spelling out because it is the kind of
        leak that survives a code review. When the authorizer denies a column,
        SQLite raises "access to customers.password_hash is prohibited". Passing
        that through tells the agent a column exists that we deliberately hid from
        `describe_schema` — the error undoes the design.

        So denials are collapsed to one message that names nothing. The hint about
        listing columns is safe: it is actionable without confirming what is hidden.
        """
        msg = str(err).lower()
        if any(m in msg for m in ("prohibited", "not authorized", "no such table", "no such column")):
            # One answer for "hidden" and "does not exist", word for word: a different one lets an agent map the schema.
            return PolicyViolation(
                "Query touches a table or column this tool does not expose. "
                "Call describe_schema and select only the columns listed there; "
                "SELECT * fails when a table has columns outside the policy. "
                "Text values go in single quotes."
            )
        if "interrupted" in msg:
            return PolicyViolation(
                f"Query exceeded the {self.policy.statement_timeout_ms}ms budget."
            )
        return PolicyViolation("SQLite could not run this query. Check the syntax.")

    def describe(self) -> dict:
        """The schema the agent is allowed to know about, and nothing else.

        An agent that can see column names it may not read will keep trying to read
        them. Showing only the permitted surface is both safer and less confusing.
        """
        touched: list = []
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            out = {}
            for table in sorted(self.policy.tables):
                try:
                    cur = conn.execute(f"PRAGMA table_info({table})")
                except sqlite3.DatabaseError:
                    continue
                cols = [
                    {"name": r[1], "type": r[2]}
                    for r in cur.fetchall()
                    if self.policy.allows_column(table, r[1])
                ]
                if cols:
                    out[table] = cols
            return out
        finally:
            conn.close()

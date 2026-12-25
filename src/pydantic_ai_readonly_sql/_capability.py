from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.toolsets import FunctionToolset
from typing_extensions import TypedDict

from ._db import Guarded
from ._policy import Policy, PolicyViolation


class SqlResult(TypedDict):
    columns: list[str]
    rows: list[list[Any]]


@dataclass
class _Spent:
    queries: int = 0
    chars: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class ReadOnlySQL(AbstractCapability[Any]):
    """Lets an agent read chosen tables of a SQLite database, and stops counting on the model to behave.

    Tables and columns are enforced by SQLite's authorizer on a read-only connection, so views, subqueries and CTEs
    are covered. The budgets are for the whole run: in code mode one program can call the tool in a loop, and a cap
    on each query says nothing about what the loop takes out.
    """

    database: str
    """Path to the SQLite file."""
    tables: Sequence[str] = ()
    """Tables the agent may read. Empty means none."""
    denied_columns: Sequence[str] = ()
    """Columns that never leave the database, as `table.column`."""
    max_rows: int = 200
    """Rows one query may return. A query that matches more gets an error, never the first part of the answer."""
    timeout_ms: int = 2000
    """Time one query may take."""
    max_queries_per_run: int = 50
    """Queries in one agent run."""
    max_chars_per_run: int = 50_000
    """Characters of results in one agent run. Counted in characters because `group_concat` fits a table in one row."""

    _spent: _Spent = field(default_factory=_Spent, init=False, repr=False, compare=False)

    async def for_run(self, ctx: RunContext[Any]) -> ReadOnlySQL:
        return replace(self)  # a fresh budget for every run

    def get_instructions(self) -> str:
        return (
            "You can read a SQLite database with sql_query. Call describe_schema first: tables and columns it does not "
            "list are not available. Results are limited for the whole run, so aggregate in SQL instead of fetching rows. "
            f"A query that matches more than {self.max_rows} rows returns an error and no rows."
        )

    def get_toolset(self) -> FunctionToolset[Any]:
        guarded = Guarded(
            self.database,
            Policy.from_dict(
                dict(tables=self.tables, denied_columns=self.denied_columns, max_rows=self.max_rows, statement_timeout_ms=self.timeout_ms)
            ),
        )
        spent = self._spent

        def describe_schema() -> dict[str, list[dict[str, str]]]:
            """List the tables and columns you can read."""
            return guarded.describe()

        def sql_query(sql: str) -> SqlResult:
            """Run one SELECT and return its rows.

            Args:
                sql: A single SELECT, or WITH ... SELECT.
            """
            with spent.lock:
                if spent.queries >= self.max_queries_per_run:
                    raise ToolFailed(f"This run has used its {self.max_queries_per_run} queries. Answer with what you have.")
                spent.queries += 1
            try:
                r = guarded.query(sql)
            except PolicyViolation as e:
                raise ModelRetry(str(e)) from None
            if r.truncated:
                # In code mode the rows go to a program, not to the model. A flag beside them is easy for the program to
                # drop, and then a total over the first rows reads like the real one.
                raise ModelRetry(
                    f"More than {self.max_rows} rows match, so nothing was returned. "
                    "Compute the answer in SQL, or page with ORDER BY and LIMIT."
                )
            size = len(json.dumps(r.rows, default=str, ensure_ascii=False))
            with spent.lock:
                left = self.max_chars_per_run - spent.chars
                if size > left:
                    raise ToolFailed(
                        f"This result has {size} characters and the run has {left} left. Nothing was returned. "
                        "Aggregate or select fewer columns."
                    )
                spent.chars += size
            return SqlResult(columns=r.columns, rows=r.rows)

        return FunctionToolset([describe_schema, sql_query])

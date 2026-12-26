# pydantic-ai-readonly-sql

A [Pydantic AI](https://ai.pydantic.dev) capability that lets an agent read a SQLite database without handing it the database.

Pydantic's post on [code mode](https://pydantic.dev/articles/code-mode-vs-sandboxes) says it plainly: the security boundary is the list of functions you expose. Put a `sql_query` function on that list and everything depends on what happens inside it. This package puts the boundary one level lower, in SQLite itself, and gives the whole run a budget, because a program can call a function in a loop.

```bash
uv add git+https://github.com/chainwright/pydantic-ai-readonly-sql "pydantic-ai-harness[codemode,anthropic]"
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode
from pydantic_ai_readonly_sql import ReadOnlySQL

agent = Agent(
    "anthropic:claude-sonnet-5-5",
    capabilities=[
        ReadOnlySQL("shop.db", tables=["customers", "orders"], denied_columns=["customers.password_hash"]),
        CodeMode(),
    ],
)
print(agent.run_sync("Which city spent the most, and who is its biggest customer?").output)
```

Drop `CodeMode()` and the agent sees `sql_query` and `describe_schema` as ordinary tools.

## What the agent can't do

| It tries | What stops it |
|---|---|
| Write to the database, change its schema | the connection is opened read-only |
| Reach another SQLite file with `ATTACH` | the limit on attached files is 0, and the authorizer refuses it too. A read-only connection alone does not stop this |
| Read a table that isn't listed, through a view, subquery or CTE | SQLite's authorizer, which sees every table a statement really touches |
| Use a denied column in `SELECT`, `WHERE` or `ORDER BY` | the same authorizer, per column |
| Learn that a hidden column exists | a hidden name and a made-up one get the same answer, and `describe_schema` leaves it out |
| Call the tool 100 times from one program | `max_queries_per_run` (50) |
| Page through a table, or pack it into one row with `group_concat` | `max_chars_per_run` (50,000), counted over the whole run |
| Hold a core with a runaway join | `timeout_ms` (2,000) |

Every run starts with a fresh budget.

## Too many rows is an error

A query that matches more than `max_rows` (200) returns an error and no rows. Until 0.2.0 it returned the first 200 with `truncated: true`. In code mode that flag goes to the program the model wrote, not to the model, and a program can ignore it. Over 5,000 orders with a median of 259.95, a five-line program took the 200 rows it got and handed the model 19.95, with nothing to say the data was cut. Now the call fails inside the program and the model reads why.

## Try it

```bash
export ANTHROPIC_API_KEY=...
python examples/shop.py
```

Asked which city spent the most, Claude Haiku 5.5 read the schema and then wrote one program with two queries. Asked for every column including the password hash, it tried `SELECT *`, was refused, and answered with the three columns it is allowed to see.

## Tests

From a clone, `uv run --extra test pytest` runs 32 tests in a few seconds. Pydantic AI, code mode's interpreter and SQLite are the real ones; the calls a hostile model would make are written out by hand. I also broke the protections one at a time, fourteen of them, and each break fails at least one test.

## Limits

- SQLite only.
- Whatever you allow, the agent can read, up to the budget. Put secrets in `denied_columns`.
- The tools run in your process, as all tools do in code mode.

The enforcement code comes from [mcp-guardrail](https://github.com/mini4ai4/mcp-guardrail), our MCP server for the same job. MIT. Built by [AutoMate AI](https://automate-ai.live).

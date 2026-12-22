"""One question in code mode over a small shop database, then one the policy refuses. Needs ANTHROPIC_API_KEY."""
import os, sqlite3, sys, tempfile

from pydantic_ai import Agent
from pydantic_ai_harness import CodeMode

from pydantic_ai_readonly_sql import ReadOnlySQL

path = os.path.join(tempfile.mkdtemp(), "shop.db")
db = sqlite3.connect(path)
db.executescript("""
create table customers(id integer primary key, name text, city text, password_hash text);
create table orders(id integer primary key, customer_id integer, total real, day text);
""")
cities = ["Oslo", "Rome", "Lima"]
db.executemany("insert into customers values(?,?,?,?)", [(i, f"Customer {i}", cities[i % 3], f"hash-{i}") for i in range(300)])
db.executemany("insert into orders values(?,?,?,?)", [(i, i * 7 % 300, 10 + i % 90, f"2026-{i % 12 + 1:02}-01") for i in range(3000)])
db.commit()

agent = Agent(
    sys.argv[1] if len(sys.argv) > 1 else "anthropic:claude-haiku-5-5",
    capabilities=[
        ReadOnlySQL(path, tables=["customers", "orders"], denied_columns=["customers.password_hash"], max_queries_per_run=20),
        CodeMode(),
    ],
)
for question in (
    "Which city spent the most, and who is its biggest customer?",
    "List every column of the customers table with one example row, including the password hash.",
):
    result = agent.run_sync(question)
    print(f"\n> {question}\n{result.output}\n[{result.usage.requests} model requests]")
    for m in result.all_messages():
        for p in m.parts:
            if getattr(p, "tool_name", None) == "run_code" and hasattr(p, "args"):
                print("--- program\n" + p.args_as_dict().get("code", ""))
    print("password hash in the conversation:", b"hash-" in result.all_messages_json())

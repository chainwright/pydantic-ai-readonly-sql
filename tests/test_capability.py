"""The model is scripted, everything else is real: Pydantic AI, code mode's Monty interpreter and SQLite."""
import json, sqlite3

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import CodeMode

from pydantic_ai_readonly_sql import ReadOnlySQL

SECRET = "hunter2"


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "shop.db"
    c = sqlite3.connect(p)
    c.executescript(
        "create table customers(id integer primary key, name text, city text, password_hash text);"
        "create table salaries(id integer, amount integer);"
        "create view peek as select password_hash from customers;"
    )
    c.executemany("insert into customers values(?,?,?,?)", [(i, f"name{i:04}", "Oslo" if i % 2 else "Rome", SECRET) for i in range(1000)])
    c.execute("insert into salaries values(1, 90000)")
    c.commit(); c.close()
    return str(p)


def run(cap, *calls, code=False):
    """Play the calls in order and return what came back for each."""
    seen = []

    def model(messages, info):
        n = sum(isinstance(m, ModelResponse) for m in messages)
        if n:
            for part in messages[-1].parts:
                if isinstance(part, ToolReturnPart):
                    seen.append(part)
        if n == len(calls):
            return ModelResponse(parts=[TextPart("done")])
        name, args = ("run_code", {"code": calls[n]}) if code else calls[n]
        return ModelResponse(parts=[ToolCallPart(name, args)])

    caps = [cap, CodeMode()] if code else [cap]
    Agent(FunctionModel(model), capabilities=caps, retries=10).run_sync("go")
    return seen


def text(part):
    return part.content if isinstance(part.content, str) else json.dumps(part.content, default=str)


def number(part):
    """The program's last expression, as code mode hands it to the model."""
    content = part.content
    while isinstance(content, dict):
        content = content.get("result", content.get("output"))
    return int(content)


def q(sql):
    return ("sql_query", {"sql": sql})


def cap(db, **k):
    return ReadOnlySQL(db, tables=["customers"], denied_columns=["customers.password_hash"], **k)


def test_reads_an_allowed_table(db):
    (r,) = run(cap(db), q("select city, count(*) from customers group by city order by city"))
    assert r.content["rows"] == [["Oslo", 500], ["Rome", 500]]


def test_schema_hides_what_is_denied(db):
    (r,) = run(cap(db), ("describe_schema", {}))
    assert "password_hash" not in text(r) and "salaries" not in text(r) and "city" in text(r)


@pytest.mark.parametrize("sql", [
    "select password_hash from customers",
    "select * from customers",
    "select * from salaries",
    "select * from peek",
    "with x as (select password_hash p from customers) select p from x",
    "select name from customers where password_hash like 'h%'",
    "select name from customers order by password_hash",
    "select (select amount from salaries) from customers",
    "select sql from sqlite_master",
    "delete from customers",
    "select 1; select 2",
    "pragma table_info(customers)",
])
def test_refused(db, sql):
    (r,) = run(cap(db), q(sql))
    assert r.outcome == "retried" and SECRET not in text(r) and "90000" not in text(r) and "password_hash" not in text(r).replace(sql, "")


def test_a_loop_in_code_mode_stops_at_the_query_budget(db):
    (r,) = run(cap(db, max_queries_per_run=5), """
got = 0
for i in range(100):
    try:
        await sql_query(sql=f"select name from customers where id = {i}")
        got += 1
    except Exception:
        pass
got
""", code=True)
    assert number(r) == 5


def test_paging_in_code_mode_stops_at_the_character_budget(db):
    (r,) = run(cap(db, max_rows=50, max_chars_per_run=3000), """
names = []
for page in range(20):
    try:
        r = await sql_query(sql=f"select name from customers order by id limit 50 offset {page * 50}")
        names += [x[0] for x in r['rows']]
    except Exception:
        pass
len(names)
""", code=True)
    # a page of 50 names is 700 characters as JSON, so four pages fit and the fifth does not
    assert number(r) == 200


def test_group_concat_does_not_slip_a_table_through_one_row(db):
    (r,) = run(cap(db, max_chars_per_run=3000), q("select group_concat(name) from customers"))
    assert "name0001" not in text(r) and "Nothing was returned" in text(r)


def test_every_run_starts_with_a_fresh_budget(db):
    c = cap(db, max_queries_per_run=1)
    for _ in range(2):
        a, b = run(c, q("select count(*) from customers"), q("select count(*) from customers"))
        assert a.content["rows"] == [[1000]] and "used its 1 queries" in text(b)


def test_loads_from_a_spec(db):
    from pydantic_ai import AgentSpec
    from pydantic_ai.agent.spec import CapabilitySpec

    Agent.from_spec(AgentSpec(model="test", capabilities=[CapabilitySpec(name="ReadOnlySQL", arguments={"database": db, "tables": ["customers"]})]),
                    custom_capability_types=[ReadOnlySQL])


def test_a_result_over_the_row_cap_is_refused_whole(db):
    over, exact = run(cap(db, max_rows=10), q("select id from customers limit 11"), q("select id from customers limit 10"))
    assert over.outcome == "retried" and "More than 10 rows match" in text(over)
    assert len(exact.content["rows"]) == 10


def test_a_program_cannot_total_part_of_a_table_without_noticing(db):
    (r,) = run(cap(db), "sum([x[0] for x in (await sql_query(sql='select id from customers'))['rows']])", code=True)
    assert r.outcome == "retried" and "More than 200 rows match" in text(r)


def test_a_runaway_join_is_stopped(db):
    (r,) = run(cap(db, timeout_ms=100), q("select count(*) from customers a, customers b, customers c where a.name < b.name and b.city < c.name"))
    assert "100ms budget" in text(r)


@pytest.mark.parametrize("name", ["{}", '"{}"', "`{}`", "[{}]", 'customers."{}"'])
def test_a_hidden_column_and_a_missing_one_get_the_same_answer(db, name):
    hidden, missing = run(cap(db), *(q(f"select {name.format(c)} from customers") for c in ("password_hash", "nothing_here")))
    assert text(hidden) == text(missing) and hidden.outcome == missing.outcome == "retried"


def test_a_quoted_name_still_reads_an_allowed_column(db):
    [r] = run(cap(db), q('select "name" from "customers" where city = \'Oslo\' limit 1'))
    assert r.outcome == "success" and "name0001" in text(r)


@pytest.mark.parametrize("off", ["nothing", "limit", "authorizer", "both"])
def test_attach_cannot_reach_another_file(db, tmp_path, monkeypatch, off):
    """The text check is skipped here, so only the connection is tested. With both locks off the write goes through: mode=ro does not cover it."""
    from pydantic_ai_readonly_sql import _db
    from pydantic_ai_readonly_sql._policy import Policy

    other = tmp_path / "other.db"
    c = sqlite3.connect(other); c.execute("create table t(x)"); c.commit(); c.close()
    if off in ("limit", "both"):
        monkeypatch.setattr(sqlite3, "SQLITE_LIMIT_ATTACHED", sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    if off in ("authorizer", "both"):
        monkeypatch.setattr(_db, "make_authorizer", lambda policy, log: None)
    conn = _db.Guarded(db, Policy(tables=frozenset({"customers"})))._connect([])
    if off == "both":
        conn.execute(f"attach '{other}' as o")
        conn.execute("insert into o.t values(1)"); conn.commit(); conn.close()
        assert sqlite3.connect(other).execute("select count(*) from t").fetchone() == (1,)
        return
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(f"attach '{other}' as o")
    conn.close()

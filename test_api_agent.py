"""Tests for the web API and the agent. The agent tests start the real tool process."""

import asyncio
import json
import logging
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import Client

import agent
import api
import config
import db
import ingest
import search
from test_core import fast_passwords, make_pdf, models, workspace  # noqa: F401  (pytest finds shared fixtures by import)

PASSWORD = "a-long-test-password"  # used only in temporary test databases


@pytest.fixture
def client(monkeypatch):
    """A test client. The rate limit starts from zero."""
    monkeypatch.setattr(api, "COUNTS", {"minute": 0, "seen": {}})
    return TestClient(api.app, base_url="http://localhost", raise_server_exceptions=False)


@pytest.fixture
def login(client, fast_passwords):  # noqa: F811
    """Returns a function: login("operator") gives the headers of a user with that role."""

    def log_in(role, name=""):
        name = name or role
        api.add_user(name, PASSWORD, role)
        token = client.post("/v1/login", json={"name": name, "password": PASSWORD}).json()["token"]
        return {"Authorization": f"Bearer {token}"}

    return log_in


def upload(client, headers, name="rule.txt", version="v1", content=b"Calibrate camera C7 every Monday."):
    """Upload one file."""
    return client.post(f"/v1/documents?name={name}&version={version}", headers=headers, content=content)


# ---------------------------------------------------------------- login and roles


def test_passwords_are_hashed_with_scrypt_and_tokens_are_not_stored(client):
    api.add_user("vera", PASSWORD, "viewer")
    token = client.post("/v1/login", json={"name": "vera", "password": PASSWORD}).json()["token"]
    stored = str(db.read("users.db", "SELECT * FROM users")) + str(db.read("users.db", "SELECT * FROM sessions"))
    assert PASSWORD not in stored and token not in stored


@pytest.mark.parametrize("body", [{"name": "vera", "password": "wrong"}, {"name": "nobody", "password": PASSWORD}])
def test_wrong_logins_look_the_same(client, login, body):
    login("viewer", "vera")
    reply = client.post("/v1/login", json=body)
    assert (reply.status_code, reply.json()["detail"]) == (401, "Wrong name or password")


def test_password_guessing_is_slowed_down(client, fast_passwords):  # noqa: F811
    codes = [client.post("/v1/login", json={"name": "x", "password": "y"}).status_code for _ in range(7)]
    assert codes == [401] * 5 + [429] * 2


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic abc", b"Bearer \xe9"])
def test_n10_bad_tokens_get_401(client, header):
    headers = {"Authorization": header} if header else {}
    assert client.get("/v1/overview", headers=headers).status_code == 401


def test_logout_expiry_and_password_change_end_a_session(client, login, monkeypatch):
    headers = login("viewer")
    client.post("/v1/logout", headers=headers, json={})
    assert client.get("/v1/runs", headers=headers).status_code == 401
    headers = login("viewer")
    api.add_user("viewer", "another-long-password", "viewer")
    assert client.get("/v1/runs", headers=headers).status_code == 401
    headers = login("viewer")
    later = time.time() + config.SESSION_HOURS * 3600 + 1
    monkeypatch.setattr(api.time, "time", lambda: later)
    assert client.get("/v1/runs", headers=headers).status_code == 401


ACTIONS = {
    "change": ("post", "/v1/tickets", {"request": "Check line B"}),
    "decide": ("post", "/v1/tickets/1/decision", {"decision": "approved"}),
    "manage": ("post", "/v1/users", {"name": "new", "password": PASSWORD, "role": "viewer"}),
}


@pytest.mark.parametrize("role", list(api.RIGHTS))
@pytest.mark.parametrize("right", list(ACTIONS))
def test_every_role_may_do_exactly_its_own_things(client, login, role, right):
    db.open_ticket("Something else", "report", "someone")
    method, path, body = ACTIONS[right]
    reply = client.request(method, path, headers=login(role), json=body)
    assert reply.status_code == (200 if right in api.RIGHTS[role] else 403)


@pytest.mark.parametrize(
    ("name", "password", "role"), [("A B", PASSWORD, "viewer"), ("ok", "short", "viewer"), ("ok", PASSWORD, "boss")]
)
def test_bad_users_are_refused(name, password, role):
    with pytest.raises(ValueError, match="name|password"):
        api.add_user(name, password, role)


# ---------------------------------------------------------------- limits, headers and errors


def test_ex_rate_limit_counts_and_forgets(client, monkeypatch):
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 3)
    assert [client.get("/health").status_code for _ in range(5)] == [200, 200, 200, 429, 429]
    now = time.time()
    monkeypatch.setattr(api.time, "time", lambda: now + 60)
    assert client.get("/health").status_code == 200
    assert len(api.COUNTS["seen"]) == 1  # n14: the old minute was forgotten


def test_n14_the_table_of_callers_cannot_grow_without_end(client):
    for number in range(10_050):
        api.too_many(f"caller {number}", 5)
    assert len(api.COUNTS["seen"]) == 10_001


def test_n36_a_forged_address_does_not_bypass_the_limit(client, monkeypatch):
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 3)
    codes = [client.get("/health", headers={"X-Forwarded-For": f"9.9.9.{n}"}).status_code for n in range(6)]
    assert codes == [200, 200, 200, 429, 429, 429]


def test_n15_too_large_requests_are_counted_and_refused(client, monkeypatch):
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 2)
    codes = [client.post("/v1/search", content=b"x" * 20_001).status_code for _ in range(3)]
    assert codes == [413, 413, 429]


def test_a_body_without_a_length_is_refused(client):
    assert client.post("/v1/search", content=iter([b"{}"])).status_code == 411


def test_n17_safe_headers_and_a_strict_page_policy(client):
    page = client.get("/")
    for reply in (page, client.get("/health"), client.get("/v1/runs")):
        assert reply.headers["x-content-type-options"] == "nosniff" and reply.headers["x-frame-options"] == "DENY"
        assert reply.headers["cache-control"] == "no-store" and len(reply.headers["x-request-id"]) == 16
    assert "unsafe" not in page.headers["content-security-policy"]
    assert " onclick=" not in page.text and " style=" not in page.text and "innerHTML" not in page.text


def test_n37_unknown_host_names_are_refused(client):
    assert client.get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_n12_errors_never_repeat_the_input(client, login):
    reply = client.post("/v1/login", json={"name": "x", "password": {"secret": "hunter2"}})
    assert reply.status_code == 422 and "hunter2" not in reply.text
    headers = {**login("viewer"), "Content-Type": "application/json"}
    assert client.post("/v1/search", headers=headers, content=b'{"question": "\\ud800"}').status_code in (400, 422)


def test_n11_a_huge_ticket_number_is_refused(client, login):
    assert client.get("/v1/tickets/99999999999999999999", headers=login("viewer")).status_code == 422


def test_n13_a_missing_folder_never_shows_its_path(client, login, monkeypatch, workspace):  # noqa: F811
    headers = login("operator")
    monkeypatch.setattr(config, "DATA_DIR", workspace / "private-folder")
    for path in ("/v1/report", "/v1/overview"):
        assert "private-folder" not in client.get(path, headers=headers).text
    assert client.get("/v1/report", headers=headers).status_code == 503


def test_an_unexpected_error_shows_nothing(client, login, monkeypatch):
    def broken():
        raise KeyError("secret detail")

    monkeypatch.setattr(ingest, "investigation_report", broken)
    reply = client.get("/v1/report", headers=login("viewer"))
    assert reply.status_code == 500 and "secret detail" not in reply.text


def test_the_log_has_no_question_and_no_token(client, login, caplog):
    headers = login("viewer")
    with caplog.at_level(logging.INFO, logger="evidenceops"):
        client.post("/v1/search", headers=headers, json={"question": "private words"})
    line = json.loads(caplog.records[-1].getMessage())
    assert (line["path"], line["status"]) == ("/v1/search", 200)
    assert "private words" not in caplog.text and headers["Authorization"][7:] not in caplog.text


def test_n19_documentation_and_the_old_addresses(client):
    assert client.get("/openapi.json").json()["info"]["version"] == "2.0"
    assert client.get("/api/health").status_code == 410


def test_n16_a_slow_upload_does_not_block_other_requests(login, monkeypatch):
    headers = login("operator")
    monkeypatch.setattr(ingest, "save_upload", lambda *a: time.sleep(1) or {})

    async def measure():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as web:
            started = time.perf_counter()
            slow = asyncio.create_task(web.post("/v1/documents?name=a.txt&version=v1", headers=headers, content=b"x"))
            await asyncio.sleep(0.1)
            await web.get("/health")
            waited = time.perf_counter() - started
            assert (await slow).status_code == 200
            return waited

    assert asyncio.run(measure()) < 0.8


# ---------------------------------------------------------------- documents and tickets


def test_the_life_of_a_document(client, login):
    headers = login("operator")
    content = b"\xef\xbb\xbfCalibrate camera C7 every Monday."
    assert upload(client, headers, content=content).json()["status"] == "CURRENT"
    assert upload(client, headers, name="../x.txt").status_code == 400
    place = "source=rule.txt&version=v1"
    assert client.get(f"/v1/documents/file?{place}", headers=headers).content == content
    question = {"question": "camera C7", "method": "bm25"}
    assert client.post("/v1/search", headers=headers, json=question).json()["results"][0]["source"] == "rule.txt"
    change = {"source": "rule.txt", "version": "v1", "action": "delete"}
    assert client.post("/v1/documents/change", headers=headers, json=change).json() == {"status": "DELETED"}
    found = client.post("/v1/search", headers=headers, json={**question, "history": True}).json()["results"]
    assert "rule.txt" not in [row["source"] for row in found]
    assert client.get(f"/v1/documents/file?{place}", headers=headers).status_code == 404
    events = client.get(f"/v1/documents/events?{place}", headers=headers).json()["items"]
    assert [(event["action"], event["actor"]) for event in events] == [
        ("created as CURRENT", "operator"),
        ("deleted", "operator"),
    ]


def test_a_changed_file_is_not_served(client, login):
    headers = login("operator")
    upload(client, headers)
    with db.writing("documents.db") as connection:
        connection.execute("UPDATE documents SET content=?", (b"tampered",))
    assert client.get("/v1/documents/file?source=rule.txt&version=v1", headers=headers).status_code == 404


def test_a_pdf_upload_through_the_api(client, login):
    reply = upload(client, login("operator"), "manual.pdf", content=make_pdf(["Torque limit is 12 Nm"]))
    assert reply.json() == {"result": "added", "status": "CURRENT", "passages": 1}


def test_the_life_of_a_ticket(client, login):
    olga, anna = login("operator", "olga"), login("approver", "anna")
    ticket = client.post("/v1/tickets", headers=olga, json={"request": "Check line B"}).json()
    path = f"/v1/tickets/{ticket['id']}"
    assert client.post(f"{path}/decision", headers=anna, json={"decision": "completed"}).status_code == 409
    for decision in ("approved", "completed"):
        assert client.post(f"{path}/decision", headers=anna, json={"decision": decision}).json()["state"] == decision
    details = client.get(path, headers=olga).json()
    assert [(event["state"], event["actor"]) for event in details["events"]] == [
        ("pending", "olga"),
        ("approved", "anna"),
        ("completed", "anna"),
    ]
    assert client.get("/v1/tickets/99", headers=olga).status_code == 404


def test_lists_have_pages(client, login):
    headers = login("viewer")
    for number in range(5):
        db.open_ticket(f"Question {number}", "report", "olga")
    page = client.get("/v1/tickets?limit=2&offset=2", headers=headers).json()["items"]
    assert [ticket["question"] for ticket in page] == ["Question 2", "Question 1"]
    assert client.get("/v1/tickets?limit=1000", headers=headers).status_code == 422
    assert client.get("/v1/documents", headers=headers).json() == {"items": []}


def test_overview_reports_file_problems(client, login):
    (config.DATA_DIR / "sop_bad.txt").write_bytes(b"\xff\x00")
    data = client.get("/v1/overview", headers=login("viewer")).json()
    assert data["passages"] > 20 and data["file_problems"][0].startswith("sop_bad.txt")


# ---------------------------------------------------------------- answers


def test_ask_gives_a_checked_answer_and_saves_it(client, login, models):  # noqa: F811
    headers = login("viewer")
    reply = client.post("/v1/ask", headers=headers, json={"question": "How often are lenses cleaned?"}).json()
    assert reply["status"] == "answered" and "48 hours" in reply["answer"] and reply["search"]["used"] == "hybrid"
    runs = client.get("/v1/runs", headers=headers).json()["items"]
    assert (runs[0]["status"], runs[0]["actor"]) == ("answered", "viewer")
    assert client.get("/v1/models", headers=headers).json()["embed"].endswith("@abc")


def test_without_ai_the_answer_is_an_honest_error(client, login):
    reply = client.post("/v1/ask", headers=login("viewer"), json={"question": "Threshold?"})
    assert reply.status_code == 503 and "switched off" in reply.json()["detail"]


def test_a_busy_model_says_so_and_frees_its_place(client):
    def work():
        raise ValueError("done")

    api.MODEL_SLOTS.acquire()
    api.MODEL_SLOTS.acquire()
    with pytest.raises(api.HTTPException, match="busy"):
        api.use_model(work)
    api.MODEL_SLOTS.release()
    api.MODEL_SLOTS.release()
    for _ in range(3):  # a failing job must give its place back
        with pytest.raises(ValueError, match="done"):
            api.use_model(work)


def test_steel_needs_the_download_first(client, login):
    assert "python main.py steel" in client.get("/v1/steel", headers=login("viewer")).json()["detail"]


# ---------------------------------------------------------------- the agent's rules

SEARCH = "search_approved_documents"
TICKET = "prepare_incident_ticket"


def step(action, ok=True, output=None):
    """One finished step."""
    return {"action": action, "ok": ok, "output": output if output is not None else {"passages": [{"id": "1"}]}}


@pytest.mark.parametrize(
    ("steps", "may_draft", "ticket_allowed"),
    [
        ([], True, False),
        ([step(SEARCH)], True, True),
        ([step(SEARCH)], False, False),
        ([step(SEARCH, ok=False, output="error")], True, False),  # ex9: a failed search
        ([step(SEARCH, output={"passages": []})], True, False),  # a search that found nothing
        ([step(SEARCH), step(TICKET)], True, False),  # only one ticket
        ([step("read_inspection_metrics:B")], True, False),
        ([step(TICKET, ok=False, output=agent.REFUSED), step(SEARCH)], True, True),  # a refusal is not a use
    ],
)
def test_ex9_when_a_ticket_may_be_prepared(steps, may_draft, ticket_allowed):
    assert (TICKET in agent.allowed_steps(steps, may_draft)) is ticket_allowed


def test_each_action_has_a_limit_and_finish_needs_a_search():
    assert "finish" not in agent.allowed_steps([], True)
    assert "finish" in agent.allowed_steps([step(SEARCH, ok=False, output="error")], True)
    assert SEARCH not in agent.allowed_steps([step(SEARCH), step(SEARCH)], True)
    assert "read_inspection_metrics:B" not in agent.allowed_steps([step("read_inspection_metrics:B")], True)


def test_n32_the_tool_process_gets_no_secrets(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-a-real-key")
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://user:secret@host/db")
    environment = agent.tool_environment("olga", False)
    assert "AWS_SECRET_ACCESS_KEY" not in environment and "secret" not in str(environment)
    assert environment["EVIDENCEOPS_MAY_DRAFT"] == "0"


def test_no_tool_can_approve():
    async def names():
        async with Client(agent.server) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    tools = asyncio.run(names())
    assert sorted(tools) == sorted({action.split(":")[0] for action in agent.STEP_LIMITS})
    assert not [name for name in tools if "approve_" in name or "decide" in name or "delete" in name]


def call(name, **arguments):
    """Call one tool inside this process."""

    async def run():
        async with Client(agent.server) as client:
            return await agent.call_tool(client, name, arguments.get("text", ""))

    return asyncio.run(run())


def test_tools_return_passages_with_sources(monkeypatch):
    ok, output = call(SEARCH, text="calibration")
    assert ok and output["used"] == "bm25" and "switched off" in output["fallback"]  # ex6: says what it did
    ok, output = call("read_inspection_metrics:B")
    assert ok and "142 of 2000" in output["passages"][1]["text"]
    ok, output = call("compare_model_deployments:B")
    assert ok and len(output["passages"]) == 2
    assert call(SEARCH, text=" ") == (False, "The tool reported an error")
    assert call(TICKET, text="Check line B")[0] is False  # not allowed without the operator's permission
    monkeypatch.setenv("EVIDENCEOPS_MAY_DRAFT", "1")
    monkeypatch.setenv("EVIDENCEOPS_ACTOR", "olga")
    assert call(TICKET, text="Check line B")[1]["state"] == "pending"
    assert db.read("tickets.db", "SELECT created_by FROM tickets") == [{"created_by": "olga"}]


def plan(*actions):
    """What the fake planner will choose, in order."""
    return [{"reason": "", "action": action, "search_text": "threshold"} for action in actions]


def test_a_full_investigation_with_the_real_tool_process(client, login, models):  # noqa: F811
    olga, anna = login("operator", "olga"), login("approver", "anna")
    models.plan = plan(TICKET, SEARCH, SEARCH, "read_inspection_metrics:B", TICKET, "finish")
    data = client.post("/v1/agent", headers=olga, json={"request": "Why did Line B reject more?", "draft": True}).json()
    assert [(row["action"], row["ok"]) for row in data["steps"]] == [
        (TICKET, False),  # refused by Python: no evidence yet
        (SEARCH, True),
        (SEARCH, True),
        ("read_inspection_metrics:B", True),
        (TICKET, True),
    ]
    assert data["steps"][1]["output"]["used"] == "hybrid"  # ex6
    ids = [row["id"] for row in data["evidence"]]
    assert len(ids) == len(set(ids))  # n30: two searches, no passage twice
    assert "metrics.csv" in {row["source"] for row in data["evidence"]}  # n31
    assert data["stopped"] == "the model finished" and data["ticket"]["state"] == "pending"
    details = client.get(f"/v1/tickets/{data['ticket']['id']}", headers=olga).json()
    assert (details["question"], details["created_by"]) == ("Why did Line B reject more?", "olga")
    path = f"/v1/tickets/{data['ticket']['id']}/decision"
    assert client.post(path, headers=olga, json={"decision": "approved"}).status_code == 403
    assert client.post(path, headers=anna, json={"decision": "approved"}).status_code == 200


def test_only_an_operator_may_let_the_agent_prepare_a_ticket(client, login):
    reply = client.post("/v1/agent", headers=login("viewer"), json={"request": "Check", "draft": True})
    assert reply.status_code == 403


def test_n33_a_failing_tool_is_recorded_and_the_run_goes_on(models, monkeypatch):  # noqa: F811
    async def broken(client, action, text):
        return (False, "The tool did not answer (TimeoutError)") if action == SEARCH else (True, {"passages": []})

    monkeypatch.setattr(agent, "call_tool", broken)
    models.plan = plan(SEARCH, "hack_everything", "read_inspection_metrics:A", SEARCH, "read_inspection_metrics:B", "x")
    result = agent.run_agent("Check line B", "olga", True)
    assert result["stopped"] == "the step limit was reached" and result["status"] == "insufficient"
    assert result["steps"][1]["output"] == agent.REFUSED
    assert db.read("ai_runs.db", "SELECT kind FROM ai_runs") == [{"kind": "agent"}]


def test_a_tool_that_raises_becomes_a_failed_step():
    class Broken:
        async def call_tool(self, *arguments, **options):
            raise TimeoutError

    assert asyncio.run(agent.call_tool(Broken(), SEARCH, "x")) == (False, "The tool did not answer (TimeoutError)")


def test_the_agent_stops_when_everything_was_used(models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(agent, "STEP_LIMITS", {SEARCH: 1})
    models.plan = plan(SEARCH)
    assert agent.run_agent("Check line B", "olga", False)["stopped"] == "every allowed action was used"


def test_two_requests_in_different_modes_never_share_an_index(models):  # noqa: F811
    one = [ingest.make_passage("one.txt", "v1", "", "p", f"apple {n}") for n in range(5)]
    two = [ingest.make_passage("two.txt", "v1", "", "p", f"apple {n}") for n in range(5)]
    wrong = []

    def ask(passages):
        for _ in range(15):
            for row in search.search(passages, "apple", "vector")["results"]:
                if row["source"] != passages[0]["source"]:
                    wrong.append(row)

    threads = [threading.Thread(target=ask, args=(passages,)) for passages in (one, two)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []

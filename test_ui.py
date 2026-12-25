"""Browser tests: a real server, a real browser, and the clicks a person would make.

They need Chrome or Edge on this computer (or: python -m playwright install chromium).
Without a browser they are skipped, and the skip says so.
"""

import socket
import threading
import time

import pytest
import uvicorn

import api
import config
from test_core import fast_passwords, models, workspace  # noqa: F401  (pytest finds shared fixtures by import)

playwright_api = pytest.importorskip("playwright.sync_api")
PASSWORD = "a-long-test-password"


@pytest.fixture(scope="module")
def browser():
    """The first browser that starts: Chrome, Edge, or Playwright's own Chromium."""
    with playwright_api.sync_playwright() as playwright:
        for channel in ("chrome", "msedge", None):
            try:
                started = playwright.chromium.launch(channel=channel)
            except playwright_api.Error:
                continue
            yield started
            started.close()
            return
        pytest.skip("no browser found; run: python -m playwright install chromium")


@pytest.fixture
def page(browser, monkeypatch, workspace, fast_passwords):  # noqa: F811
    """Start the real server on a free port and open the dashboard. Fails on any browser error."""
    monkeypatch.setattr(api, "COUNTS", {"minute": 0, "seen": {}})
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 100_000)
    for name, role in (("olga", "operator"), ("anna", "approver"), ("vera", "viewer")):
        api.add_user(name, PASSWORD, role)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api.app, port=port, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    tab = browser.new_page()
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.goto(f"http://127.0.0.1:{port}/")
    yield tab
    tab.close()
    server.should_exit = True
    thread.join()
    assert errors == []


def log_in(page, name):
    """Type a name and password and press the button."""
    page.fill("#name", name)
    page.fill("#password", PASSWORD)
    page.click("#login button")
    page.wait_for_selector("#app:not([hidden])")


def open_section(page, name):
    """Press one button of the menu."""
    page.click(f"nav button[data-section={name}]")


def expect_text(page, place, text):
    """Wait until this text is visible."""
    playwright_api.expect(page.locator(place)).to_contain_text(text)


def test_login_wrong_then_right_then_logout(page):
    page.fill("#name", "vera")
    page.fill("#password", "wrong")
    page.click("#login button")
    expect_text(page, "#message", "Wrong name or password")
    log_in(page, "vera")
    expect_text(page, "#who", "vera (viewer)")
    page.click("#logout")
    page.wait_for_selector("#login:not([hidden])")


def test_search_in_english_and_chinese(page):
    log_in(page, "vera")
    page.select_option("#method", "bm25")
    page.fill("#question", "Which part replaces the C2 lens?")
    page.click("#search-button")
    expect_text(page, "#ask-output", "PN-1024-A")
    page.fill("#question", "鏡頭清潔紀錄要保存多久？")
    page.click("#search-button")
    expect_text(page, "#ask-output", "必須保存一年")


def test_ask_shows_the_checked_answer_with_its_source(page, models):  # noqa: F811
    log_in(page, "vera")
    page.fill("#question", "How often are the lenses cleaned?")
    page.click("#ask-button")
    expect_text(page, "#ask-output", "Answer: answered")
    expect_text(page, "#ask-output", "Checked claim, E1")
    models.supported = False
    page.click("#ask-button")
    expect_text(page, "#ask-output", "Answer: withheld")


def test_upload_replace_delete_and_restore(page):
    log_in(page, "olga")
    open_section(page, "documents")
    for version, text in (("v1", b"Vintage rule"), ("v2", b"Current rule")):
        page.set_input_files("#file", {"name": "rule.txt", "mimeType": "text/plain", "buffer": text})
        page.fill("#version", version)
        page.click("#upload-button")
        expect_text(page, "#message", "Upload: added")
    old = page.locator("#documents-output .card", has_text="v1")
    expect_text(page, "#documents-output .card:nth-child(2)", "OLD")
    old.get_by_role("button", name="Delete").click()
    expect_text(page, "#documents-output .card:nth-child(2)", "DELETED")
    old.get_by_role("button", name="Restore").click()
    expect_text(page, "#documents-output .card:nth-child(2)", "CURRENT")
    with page.expect_download() as download:
        old.get_by_role("button", name="Download").click()
    assert download.value.suggested_filename == "rule.txt"


def test_a_document_cannot_run_code_in_the_page(page):
    log_in(page, "olga")
    open_section(page, "documents")
    attack = b"<img src=x onerror=\"document.title='hacked'\"><script>document.title='hacked'</script> quasar"
    page.set_input_files("#file", {"name": "attack.txt", "mimeType": "text/plain", "buffer": attack})
    page.fill("#version", "v1")
    page.click("#upload-button")
    expect_text(page, "#message", "Upload: added")
    open_section(page, "ask")
    page.select_option("#method", "bm25")
    page.fill("#question", "quasar")
    page.click("#search-button")
    expect_text(page, "#ask-output", "<img src=x onerror=")  # shown as text
    assert page.title() == "EvidenceOps" and page.locator("#ask-output img").count() == 0


def test_a_ticket_needs_a_second_person(page):
    log_in(page, "olga")
    open_section(page, "tickets")
    page.fill("#ticket-text", "Review the Line B rejections")
    page.click("#ticket-button")
    page.get_by_role("button", name="Mark approved").click()
    expect_text(page, "#message", "The role operator may not do this")
    page.click("#logout")
    log_in(page, "anna")
    open_section(page, "tickets")
    page.click("#tickets-button")
    page.get_by_role("button", name="Mark approved").click()
    expect_text(page, "#tickets-output", "approved · by olga")
    page.get_by_role("button", name="History").click()
    expect_text(page, "#tickets-output", "approved by anna")


def test_records_and_a_small_screen(page):
    page.set_viewport_size({"width": 375, "height": 800})
    log_in(page, "vera")
    open_section(page, "records")
    page.click("#report-button")
    expect_text(page, "#records-output", "142 of 2000")
    page.click("#steel-button")
    expect_text(page, "#message", "The steel data is not downloaded")
    page.click("#status-button")
    expect_text(page, "#records-output", "pending_tickets: 0")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

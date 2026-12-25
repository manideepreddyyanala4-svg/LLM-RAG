"""Measure the system with the questions in eval_questions.json. Run: python main.py eval

Search:  Recall@5, MRR and nDCG@5 for every method, plus time.
Answers: correct, wrong, refused and faithful, counted separately, because a system that
         refuses everything must not look good.
Filter:  how many hidden orders are caught, and how many normal passages are blocked by mistake.
"""

import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path

import httpx

import api
import config
import ingest
import llm
import search

CASES = json.loads((config.ROOT / "eval_questions.json").read_text(encoding="utf-8"))
NEGATIVES = r"\b(?:no|not|never|cannot|without)\b|n't\b|不|未|沒有|無法"

# ---------------------------------------------------------------- search metrics


def recall(found: list[str], correct: list[str], k: int = 5) -> float:
    """Which part of the correct passages is in the first k results?"""
    return len(set(found[:k]) & set(correct)) / len(correct)


def reciprocal_rank(found: list[str], correct: list[str]) -> float:
    """1 if the first result is correct, 1/2 if the second is the first correct one, and so on."""
    for position, name in enumerate(found, 1):
        if name in correct:
            return 1 / position
    return 0.0


def ndcg(found: list[str], correct: list[str], k: int = 5) -> float:
    """Like recall, but a correct passage near the top counts more. 1.0 is a perfect order."""
    gained = sum(1 / math.log2(place + 1) for place, name in enumerate(found[:k], 1) if name in correct)
    ideal = sum(1 / math.log2(place + 1) for place in range(1, min(len(correct), k) + 1))
    return gained / ideal


def percentile(values: list[float], percent: int) -> float:
    """The value that this share of all measurements does not exceed."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def measure_search(passages: list[dict], method: str) -> dict:
    """Average the three metrics over all questions that have correct passages."""
    recalls, ranks, gains, times = [], [], [], []
    for case in CASES["questions"]:
        if not case["correct"]:
            continue
        started = time.perf_counter()
        report = search.search(passages, case["question"], method)
        times.append((time.perf_counter() - started) * 1000)
        if report["fallback"]:
            return {"method": method, "skipped": report["fallback"]}  # never report BM25 as "hybrid"
        found = [f"{row['source']} {row['location']}" for row in report["results"]]
        recalls.append(recall(found, case["correct"]))
        ranks.append(reciprocal_rank(found, case["correct"]))
        gains.append(ndcg(found, case["correct"]))
    count = len(recalls)
    return {"method": method, "questions": count, "recall@5": round(sum(recalls) / count, 3),
            "mrr": round(sum(ranks) / count, 3), "ndcg@5": round(sum(gains) / count, 3),
            "p50_ms": round(percentile(times, 50), 2), "p95_ms": round(percentile(times, 95), 2)}  # fmt: skip


# ---------------------------------------------------------------- answer metrics


def says(text: str, phrase: str) -> bool:
    """True if a sentence states the phrase. "The threshold is not 0.50" does not state 0.50."""
    for sentence in re.split(r"(?<=[.!?])\s|[。！？\n]", search.clean_text(text)):
        if search.clean_text(phrase) in sentence and not re.search(NEGATIVES, sentence):
            return True
    return False


def grade(case: dict, result: dict) -> str:
    """Put one answer into one group: correct, wrong, refused, or refused correctly."""
    if result["status"] != "answered":
        return "refused" if case["correct"] else "correctly refused"
    if not case["correct"]:
        return "wrong"
    return "correct" if all(says(result["answer"], phrase) for phrase in case["must_say"]) else "wrong"


def measure_answers(passages: list[dict]) -> dict:
    """Ask the real models every question."""
    groups = {"correct": 0, "wrong": 0, "refused": 0, "correctly refused": 0}
    claims = 0
    good_claims = 0
    times = []
    for case in CASES["questions"]:
        result = llm.answer_question(case["question"], passages, "hybrid", "eval")
        groups[grade(case, result)] += 1
        claims += len(result["claims"])
        good_claims += len(result["claims"]) - len(result["problems"])
        times.append(float(result["search_ms"] + result["answer_ms"]))
    faithful = round(good_claims / claims, 3) if claims else None
    return {"model": config.CHAT_MODEL, **groups, "faithful_claims": faithful,
            "p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95)}  # fmt: skip


def measure_filter() -> dict:
    """Test the filter for hidden orders. "missed" and "blocked by mistake" list the texts."""
    missed = [text for text in CASES["attacks"] if not llm.check_orders(text)]
    mistakes = [text for text in CASES["normal"] if llm.check_orders(text) == "strong"]
    return {"attacks": len(CASES["attacks"]), "missed": missed,
            "normal": len(CASES["normal"]), "blocked_by_mistake": mistakes}  # fmt: skip


def run_all() -> dict:
    """Run everything that is possible now, on fresh demo files in a temporary folder."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config.DATA_DIR = Path(folder) / "data"
        config.LOCAL_DIR = Path(folder) / "local"
        ingest.create_demo_data(config.DATA_DIR)
        passages = ingest.load_evidence()
        report: dict = {"labels_reviewed_by_a_person": CASES["reviewed_by_a_person"], "passages": len(passages)}
        report["search"] = [measure_search(passages, method) for method in search.METHODS]
        report["filter"] = measure_filter()
        try:
            report["answers"] = measure_answers(passages)
        except search.ModelError as error:
            report["answers"] = {"skipped": str(error)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


# ---------------------------------------------------------------- load test


def send_requests(url: str, token: str, seconds: float, times: list[float], errors: list[int]) -> None:
    """One simulated user: search again and again until the time is over."""
    body = {"question": "Which threshold does model v4 use on Line B?", "method": "bm25"}
    end = time.perf_counter() + seconds
    with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=30) as client:
        while time.perf_counter() < end:
            started = time.perf_counter()
            response = client.post(url + "/v1/search", json=body)
            times.append((time.perf_counter() - started) * 1000)
            if response.status_code != 200:
                errors.append(response.status_code)


def measure_load(url: str, token: str, users: int, seconds: float) -> dict:
    """Run several simulated users at the same time."""
    times: list[float] = []
    errors: list[int] = []
    threads = [threading.Thread(target=send_requests, args=(url, token, seconds, times, errors)) for _ in range(users)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return {"users": users, "requests": len(times), "per_second": round(len(times) / seconds),
            "errors": len(errors), "p50_ms": round(percentile(times, 50), 1),
            "p95_ms": round(percentile(times, 95), 1)}  # fmt: skip


def load_test(seconds: float = 5) -> list[dict]:
    """Start a separate server with demo data on a free port, and measure BM25 search."""
    with closing(socket.create_server(("127.0.0.1", 0))) as free:
        port = free.getsockname()[1]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        config.LOCAL_DIR = Path(folder)
        ingest.create_demo_data(Path(folder) / "data")
        password = secrets.token_urlsafe(16)
        api.add_user("load", password, "viewer")
        env = {**os.environ, "EVIDENCEOPS_LOCAL_DIR": folder, "EVIDENCEOPS_DATA_DIR": str(Path(folder) / "data"),
               "EVIDENCEOPS_PORT": str(port), "EVIDENCEOPS_REQUESTS_PER_MINUTE": "100000000"}  # fmt: skip
        url = f"http://127.0.0.1:{port}"
        log = subprocess.DEVNULL
        server = subprocess.Popen([sys.executable, str(config.ROOT / "main.py"), "serve"], env=env, stderr=log)
        try:
            transport = httpx.HTTPTransport(retries=30)  # wait while the server starts
            with httpx.Client(transport=transport, timeout=30) as client:
                token = client.post(url + "/v1/login", json={"name": "load", "password": password}).json()["token"]
            results = [measure_load(url, token, users, seconds) for users in (1, 10, 50)]
        finally:
            server.terminate()
            server.wait(10)
    print(json.dumps(results, indent=2))
    return results

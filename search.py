"""Find the passages that best match a question.

keyword   counts shared terms
bm25      like keyword, but rare terms and short passages count more
vector    compares meaning, using embeddings from a local model
hybrid    runs bm25 and vector, then merges the two rankings
rerank    hybrid, then a small local model puts the best 20 in a better order
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

import httpx
import numpy as np

import config
import db

METHODS = ("keyword", "bm25", "vector", "hybrid", "rerank")
STOP_WORDS = set(
    "a an and are as at be by did do does for from had has have how in is it its of on or that the "
    "this to was were what when where which who why will with".split()
)
CHINESE = r"[\u3400-\u9fff\uf900-\ufaff]+"
WORD = r"[a-z0-9]+(?:[-_.,][a-z0-9]+)*"  # "calibration", "0.45", "pn-1024-a", "2026-10-03"
NUMBER = r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)([a-z]{0,4})"  # "0.45", "1,941", "48h"


# ---------------------------------------------------------------- cleaning text and finding terms


def clean_text(text: str) -> str:
    """Lowercase, turn full-width letters into normal ones, and remove invisible characters."""
    text = unicodedata.normalize("NFKC", text)  # full-width "B" and "0.5" become plain "B" and "0.5"
    visible = [char for char in text if unicodedata.category(char) != "Cf"]  # Cf = zero-width marks
    return "".join(visible).lower()


def plain_number(text: str) -> str:
    """Write one value in one way: "0.450" -> "0.45", "1,941" -> "1941", "48.0" -> "48"."""
    try:
        return format(Decimal(text.replace(",", "")).normalize(), "f")
    except InvalidOperation:
        return text  # for example an IP address


def word_terms(word: str) -> list[str]:
    """Search terms for one word, number or part code."""
    number = re.fullmatch(NUMBER, word)
    if number:
        return [plain_number(number[1])] + ([number[2]] if number[2] else [])  # "48h" -> 48, h
    if not re.search(r"\d", word):
        return [part for part in re.split(r"[-_.,]", word) if len(part) > 1 and part not in STOP_WORDS]
    if not re.search(r"[a-z]", word):
        return [plain_number(part) for part in re.split(r"[-_,]", word)]  # "0.60-0.65" -> 0.6, 0.65
    # A part code: "pn-1024-a" -> pn1024a, pn, 1024. So it is found whole or by its number.
    parts = [part for part in re.findall(r"[a-z]+|\d+", word) if len(part) > 1]
    return [re.sub(r"[-_.,]", "", word)] + parts


def find_terms(text: str, is_question: bool = False) -> list[str]:
    """All search terms of a text, repeats kept."""
    text = clean_text(text)
    terms = []
    for word in re.findall(WORD, text):
        terms.extend(word_terms(word))
    # "Line B" and its Chinese form both become "line:b", so they match across languages.
    for english, chinese in re.findall(r"\bline[\s:]+([a-z])\b|(?<![a-z0-9])([a-z])\s*(?:產線|線)", text):
        terms.append("line:" + (english or chinese))
    # Chinese has no spaces, so use neighbouring pairs. Passages also keep single characters:
    # that way a question of only one character still finds something.
    for run in re.findall(CHINESE, text):
        pairs = [run[i : i + 2] for i in range(len(run) - 1)]
        if is_question:
            terms.extend(pairs or [run])
        else:
            terms.extend(pairs + list(run))
    return terms


def find_numbers(text: str) -> set[str]:
    """The numbers of a text, for checking claims. The 4 in "v4" is a name, not a number."""
    found: set[str] = set()
    for word in re.findall(WORD, clean_text(text)):
        if re.fullmatch(NUMBER, word) or not re.search(r"[a-z]", word):
            found.update(term for term in word_terms(word) if re.search(r"\d", term))
    return found


def find_codes(text: str) -> set[str]:
    """Part codes and versions of a text, such as pn1024a and v4."""
    found = set()
    for word in re.findall(WORD, clean_text(text)):
        if re.search(r"\d", word) and re.search(r"[a-z]", word) and not re.fullmatch(NUMBER, word):
            found.add(word_terms(word)[0])
    return found


# ---------------------------------------------------------------- ranking by words


def take_best(rows: list[dict], limit: int) -> list[dict]:
    """The rows with the highest score. Equal scores keep the order of the documents."""

    def score(row: dict) -> float:
        """What to sort by."""
        return row["score"]

    return sorted(rows, key=score, reverse=True)[:limit]


def search_keyword(passages: list[dict], question: str, limit: int = config.TOP_K) -> list[dict]:
    """Score = how many different terms the question and the passage share."""
    wanted = set(find_terms(question, is_question=True))
    rows = []
    for passage in passages:
        shared = wanted & set(find_terms(passage["text"]))
        if shared:
            rows.append({**passage, "score": len(shared)})
    return take_best(rows, limit)


def search_bm25(passages: list[dict], question: str, limit: int = config.TOP_K) -> list[dict]:
    """BM25: a rare term is worth more, repeats help less and less, long passages lose a little."""
    wanted = set(find_terms(question, is_question=True))
    counts = [Counter(find_terms(passage["text"])) for passage in passages]
    lengths = [sum(count.values()) for count in counts]
    if not sum(lengths):
        return []
    average = sum(lengths) / len(lengths)
    rows = []
    for passage, count, length in zip(passages, counts, lengths, strict=True):
        score = 0.0
        for term in sorted(wanted):
            if not count[term]:
                continue
            containing = sum(1 for other in counts if term in other)
            rarity = math.log(1 + (len(passages) - containing + 0.5) / (containing + 0.5))
            length_penalty = 1.2 * (0.25 + 0.75 * length / average)
            score += rarity * count[term] * 2.2 / (count[term] + length_penalty)
        if score:
            rows.append({**passage, "score": round(score, 6)})
    return take_best(rows, limit)


# ---------------------------------------------------------------- talking to local model servers


class ModelError(RuntimeError):
    """A model server is missing, slow, or gave a bad reply. The message is safe to show."""


# One shared client, because creating one takes 30 ms. trust_env=False ignores proxy settings, and
# httpx does not follow redirects, so a request cannot be sent anywhere else.
LOCAL_HTTP = httpx.Client(trust_env=False)


def call_local(url: str, payload: dict | None = None) -> dict:
    """Send JSON to a model server on this computer and return its JSON reply."""
    method = "GET" if payload is None else "POST"
    for attempt in (1, 2):
        try:
            response = LOCAL_HTTP.request(method, url, json=payload, timeout=config.MODEL_TIMEOUT)
            break
        except httpx.ConnectError as error:  # safe to repeat: nothing was sent yet
            if attempt == 2:
                raise ModelError("The local model server is not running") from error
        except httpx.HTTPError as error:  # timeouts and broken replies
            raise ModelError(f"The local model server failed: {type(error).__name__}") from error
    if response.status_code != 200:
        raise ModelError(f"The local model server answered with status {response.status_code}")
    try:
        reply = response.json()
    except ValueError as error:
        raise ModelError("The local model server did not send JSON") from error
    if not isinstance(reply, dict):
        raise ModelError("The local model server sent an unexpected reply")
    return reply


def installed_model(name: str) -> str:
    """Return "name@digest" for an installed model. The digest changes when the model changes."""
    if not config.AI_ENABLED:
        raise ModelError("AI is switched off. Set EVIDENCEOPS_AI_ENABLED=1")
    full_name = name if ":" in name else name + ":latest"  # Ollama always lists a tag
    for model in call_local(config.OLLAMA_URL + "/api/tags").get("models", []):
        if model.get("name") == full_name:
            return f"{full_name}@{model.get('digest', '')}"
    raise ModelError(f"The model is not installed. Run: ollama pull {name}")


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors, 16 at a time."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        # truncate=False: fail loudly instead of silently cutting a long text.
        payload = {"model": config.EMBED_MODEL, "input": batch, "truncate": False}
        reply = call_local(config.OLLAMA_URL + "/api/embed", payload).get("embeddings")
        if not isinstance(reply, list) or len(reply) != len(batch):
            raise ModelError("The embedding model returned the wrong number of vectors")
        vectors.extend(reply)
    return vectors


# ---------------------------------------------------------------- ranking by meaning


class VectorIndex:
    """All passage vectors in one table of numbers. Every row is scaled to length 1 once,
    so one search is a single matrix multiplication instead of a Python loop."""

    def __init__(self, passages: list[dict], vectors: list) -> None:
        """Check the vectors and scale them."""
        sizes = {len(vector) for vector in vectors}
        if len(passages) != len(vectors) or len(sizes) != 1:
            raise ValueError("Every passage needs one vector, all of the same size")
        table = np.array(vectors, dtype=np.float32)
        lengths = np.linalg.norm(table, axis=1)
        if not np.isfinite(table).all() or not lengths.all():
            raise ValueError("A vector contains an invalid number or only zeros")
        self.passages = passages
        self.table = table / lengths[:, None]

    def search(self, question_vector: list, limit: int = config.TOP_K) -> list[dict]:
        """Cosine similarity between the question and every passage, best first."""
        vector = np.array(question_vector, dtype=np.float32)
        length = np.linalg.norm(vector)
        if vector.shape != (self.table.shape[1],) or not np.isfinite(length) or length == 0:
            raise ValueError("The question vector does not fit this index")
        scores = self.table @ (vector / length)
        best = np.argsort(-scores, kind="stable")[:limit]
        return [{**self.passages[row], "score": round(float(scores[row]), 6)} for row in best]


# The last index, reused until a document or the model changes. Key and index are stored together as
# one pair, so two requests at the same time can never mix Mode A and Mode B.
LAST_INDEX: dict = {"pair": ("", None)}


def update_vectors(passages: list[dict], model: str) -> dict:
    """Embed the passages that have no stored vector yet. Returns all vectors by passage id."""
    vectors = db.load_vectors(model)
    missing = [passage for passage in passages if passage["id"] not in vectors]
    if missing:
        new = dict(zip([p["id"] for p in missing], embed([p["text"] for p in missing]), strict=True))
        db.save_vectors(model, new)
        vectors.update(new)
    return vectors


def search_vector(passages: list[dict], question: str, limit: int = config.TOP_K) -> list[dict]:
    """Find passages with a similar meaning, in memory or in PostgreSQL."""
    if not passages:
        return []
    model = installed_model(config.EMBED_MODEL)
    ids = [passage["id"] for passage in passages]
    key = hashlib.sha256("\n".join([model, config.DATABASE_URL, *ids]).encode()).hexdigest()
    # The authors of the Qwen embedding model recommend this wording for questions only.
    task = "Instruct: Given a factory quality question, retrieve passages that answer it\nQuery: "
    saved_key, index = LAST_INDEX["pair"]
    if saved_key != key:
        vectors = update_vectors(passages, model)
        index = VectorIndex(passages, [vectors[passage_id] for passage_id in ids])
        if config.DATABASE_URL:
            chosen = {passage_id: vectors[passage_id] for passage_id in ids}
            db.pg_save_vectors(model, chosen, index.table.shape[1])
        LAST_INDEX["pair"] = (key, index)
    question_vector = embed([task + question])[0]
    if not config.DATABASE_URL:
        return index.search(question_vector, limit)
    by_id = {passage["id"]: passage for passage in passages}
    rows = db.pg_search(model, question_vector, ids, limit)
    return [{**by_id[passage_id], "score": round(score, 6)} for passage_id, score in rows]


# ---------------------------------------------------------------- merging and reranking


def merge_rankings(rankings: list[list[dict]], limit: int = config.TOP_K) -> list[dict]:
    """Reciprocal Rank Fusion: a passage earns 1 / (60 + position) in every ranking.

    Only positions count, so BM25 scores and cosine scores never need the same scale.
    """
    merged: dict[str, dict] = {}
    for ranking in rankings:
        for position, row in enumerate(ranking, 1):
            if row["id"] not in merged:
                merged[row["id"]] = {**row, "score": 0.0}
            merged[row["id"]]["score"] += 1 / (60 + position)
    return take_best(list(merged.values()), limit)


def rerank(question: str, rows: list[dict], limit: int = config.TOP_K) -> list[dict]:
    """Let a reranking model read question and passage together. Slower, so only for the best 20."""
    if not config.RERANK_MODEL:
        raise ModelError("No reranking model is configured")
    texts = [row["text"] for row in rows]
    payload = {"model": config.RERANK_MODEL, "query": question, "documents": texts}
    reply = call_local(config.RERANK_URL + "/v1/rerank", payload)
    try:
        scored = [{**rows[r["index"]], "score": float(r["relevance_score"])} for r in reply["results"]]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ModelError("The reranking model sent an unexpected reply") from error
    return take_best(scored, limit)


def search(passages: list[dict], question: str, method: str = "hybrid", limit: int = config.TOP_K) -> dict:
    """Run one method. If a model is missing, fall back to BM25 and say so in "fallback"."""
    if method not in METHODS:
        raise ValueError("Choose one of: " + ", ".join(METHODS))
    report = {"method": method, "used": method, "fallback": "", "searched": len(passages)}
    if method == "keyword":
        return {**report, "results": search_keyword(passages, question, limit)}
    if method == "bm25":
        return {**report, "results": search_bm25(passages, question, limit)}
    # Take 20 from each side before merging. A passage that is number 8 in both lists is often
    # better than one that is number 1 in a single list, and V1 threw it away.
    by_words = search_bm25(passages, question, config.CANDIDATES)
    try:
        by_meaning = search_vector(passages, question, config.CANDIDATES)
    except (ModelError, ConnectionError) as error:  # ConnectionError: PostgreSQL is down
        return {**report, "used": "bm25", "fallback": str(error), "results": by_words[:limit]}
    if method == "vector":
        return {**report, "results": by_meaning[:limit]}
    merged = merge_rankings([by_words, by_meaning], config.CANDIDATES)
    if method == "rerank":
        try:
            merged = rerank(question, merged, limit)
        except ModelError as error:
            report.update(used="hybrid", fallback=str(error))
    return {**report, "results": merged[:limit]}

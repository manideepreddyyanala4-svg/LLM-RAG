"""Turn files into evidence passages, and calculate facts from the records in plain Python.

Mode A ("synthetic"): SOP text files, two CSV files, and documents that users uploaded.
Mode B ("steel"):     the real UCI Steel Plates Faults dataset. The two are never mixed.

A passage is a dictionary: id, source, version, status, location, text.
"""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
from pypdf import PdfReader

import config
import db

LONGEST_PASSAGE = 1200  # characters, far below what the embedding model accepts
OVERLAP = 150  # characters repeated between two pieces, so a fact is not cut in half
CURRENT = ("", "ACTIVE", "CURRENT", "有效")  # CSV records have no status, so "" counts as current
FILE_NAME = re.compile(r"[A-Za-z0-9_-]{1,50}\.(txt|pdf)")
WINDOWS_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)\..*", re.IGNORECASE)

# ---------------------------------------------------------------- reading text


def decode_text(content: bytes) -> str:
    """Turn bytes into text. Taiwanese files are often Big5 (CP950), not UTF-8."""
    encodings = ["utf-8-sig", "cp950"]  # utf-8-sig also removes the invisible BOM mark
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    for encoding in encodings:
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text.replace("\r\n", "\n")  # Windows line ends would hide the blank lines
    raise ValueError("The file is not readable text. Save it as UTF-8 and try again")


def read_header(text: str) -> tuple[str, str]:
    """Return (version, status) from the first paragraph only, never from the body."""
    header = text.lstrip().split("\n\n")[0]
    version = re.search(r"^(?:DOCUMENT ID|文件編號)\s*[:：]\s*(.+)$", header, re.MULTILINE)
    status = re.search(r"^(?:STATUS|狀態)\s*[:：]\s*(.+)$", header, re.MULTILINE)
    return (version[1].strip() if version else "unknown", status[1].strip() if status else "")


def split_long(paragraph: str) -> list[str]:
    """Cut a long paragraph at line or sentence ends into pieces that overlap a little."""
    if len(paragraph) <= LONGEST_PASSAGE:
        return [paragraph]
    lines = paragraph.split("\n")
    # A table (every line has a "|" or a tab) keeps its heading on every piece.
    is_table = len(lines) > 2 and all("|" in line or "\t" in line for line in lines)
    heading = lines[0][:200] + "\n" if is_table else ""
    pieces = []
    start = 0
    while start < len(paragraph):
        end = min(start + LONGEST_PASSAGE - len(heading), len(paragraph))
        if end < len(paragraph):
            window = paragraph[start:end]
            stops = [window.rfind(mark) for mark in ("\n", "。", ". ", "；")]
            if max(stops) > LONGEST_PASSAGE // 2:  # otherwise there is no good place: cut anyway
                end = start + max(stops) + 1
        prefix = heading if start > 0 else ""
        pieces.append((prefix + paragraph[start:end]).strip())
        if end == len(paragraph):
            break
        start = end if is_table else end - OVERLAP
    return pieces


def split_passages(text: str, unit: str = "paragraph") -> list[tuple[str, str]]:
    """Split text at blank lines. Returns pairs such as ("paragraph 3 part 2", "...")."""
    passages = []
    for number, paragraph in enumerate(re.split(r"\n\s*\n", text), 1):
        if not paragraph.strip():
            continue
        pieces = split_long(paragraph.strip())
        for part, piece in enumerate(pieces, 1):
            location = f"{unit} {number}"
            if len(pieces) > 1:
                location += f" part {part}"
            passages.append((location, piece))
    return passages


def make_passage(source: str, version: str, status: str, location: str, text: str) -> dict:
    """Build one passage. Its id changes when the text changes, so old vectors are never reused."""
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    passage_id = f"{source}|{version}|{location}|{text_hash}"
    return {"id": passage_id, "source": source, "version": version, "status": status,
            "location": location, "text": text}  # fmt: skip


# ---------------------------------------------------------------- PDF


def read_pdf_pages(content: bytes) -> list[str]:
    """The text of every page. Runs in the separate process started by extract_pdf."""
    reader = PdfReader(io.BytesIO(content))
    if reader.is_encrypted or not 1 <= len(reader.pages) <= 50:
        raise ValueError("The PDF must have 1 to 50 pages and no password")
    return [page.extract_text() or "" for page in reader.pages]


def extract_pdf(content: bytes) -> list[str]:
    """Read a PDF in its own process. A damaged or hostile file can then only hurt that process,
    and it is stopped after 20 seconds."""
    if not content.startswith(b"%PDF-"):
        raise ValueError("This is not a PDF file")
    command = [sys.executable, str(Path(__file__).resolve())]
    try:
        result = subprocess.run(command, input=content, capture_output=True, timeout=20, check=False)
    except subprocess.TimeoutExpired as error:
        raise ValueError("Reading the PDF took too long") from error
    if result.returncode != 0:
        raise ValueError("The PDF is damaged, has a password, or has more than 50 pages")
    pages = json.loads(result.stdout)
    for number, text in enumerate(pages, 1):
        if not text.strip():
            raise ValueError(f"Page {number} has no text. It is probably a scan: run OCR on it first")
    return pages


# ---------------------------------------------------------------- uploads


def save_upload(name: str, version: str, content: bytes, actor: str) -> dict:
    """Check, read, split and store one uploaded .txt or .pdf file."""
    if not FILE_NAME.fullmatch(name) or WINDOWS_RESERVED.fullmatch(name):
        raise ValueError("Use a simple file name such as procedure_1.txt or manual.pdf")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,40}", version):
        raise ValueError("Use a simple version name such as v2")
    if (config.DATA_DIR / name).exists():
        raise ValueError("That name belongs to an original starter file, which is read-only")
    if name.endswith(".pdf"):
        passages = []
        for number, page in enumerate(extract_pdf(content), 1):
            for part, piece in enumerate(split_long(page.strip()), 1):
                passages.append((f"page {number} part {part}", piece))
        status = ""
    else:
        text = decode_text(content)
        passages = split_passages(text)
        status = read_header(text)[1]
    if not passages:
        raise ValueError("The file contains no text")
    # A file that calls itself SUPERSEDED or DRAFT must not be served as current evidence.
    stored_status = "CURRENT" if status.upper() in CURRENT else "NOT CURRENT"
    outcome = db.save_document(name, version, stored_status, content, passages, actor)
    return {"result": outcome, "status": stored_status, "passages": len(passages)}


# ---------------------------------------------------------------- Mode A evidence


def read_csv(name: str) -> list[dict]:
    """Read one small CSV file from the evidence folder. Each row also gets its record number."""
    text = decode_text((config.DATA_DIR / name).read_bytes())
    rows = []
    for number, row in enumerate(csv.DictReader(io.StringIO(text)), 1):
        if None in row or None in row.values():
            raise ValueError(f"{name}: record {number} has the wrong number of columns")
        rows.append({"record": number, **row})
    return rows


def read_starter_files() -> tuple[list[dict], list[str]]:
    """Return (passages, problems). One unreadable file is reported; it does not stop the others."""
    passages = []
    problems = []
    if not config.DATA_DIR.is_dir():
        return [], ["The evidence folder is missing. Run: python main.py demo"]
    for path in sorted(config.DATA_DIR.glob("sop*.txt")):
        try:
            text = decode_text(path.read_bytes())
        except (OSError, ValueError) as error:
            problems.append(f"{path.name}: {error}")
            continue
        version, status = read_header(text)
        if not status:
            status = "UNKNOWN"
            problems.append(f"{path.name}: no STATUS line, so it is not used as evidence")
        for location, piece in split_passages(text):
            passages.append(make_passage(path.name, version, status, location, piece))
    for name in ("metrics.csv", "deployments.csv"):
        try:
            for row in read_csv(name):
                fields = [f"{key}: {value}" for key, value in row.items() if key != "record"]
                passages.append(make_passage(name, "records", "", f"record {row['record']}", "; ".join(fields)))
        except (OSError, ValueError) as error:
            problems.append(f"{name}: {error if isinstance(error, ValueError) else 'missing'}")
    return passages, problems


def load_evidence(dataset: str = "synthetic", history: bool = False) -> list[dict]:
    """All passages that may be searched. history=True adds old versions, but never deleted ones."""
    if dataset == "steel":
        return steel_passages()
    passages = read_starter_files()[0]
    sql = """SELECT d.source, d.version, d.status, c.location, c.text FROM documents d
             JOIN chunks c ON c.document_id = d.id WHERE d.status != 'DELETED' ORDER BY d.id, c.position"""
    for row in db.read("documents.db", sql):
        passages.append(make_passage(row["source"], row["version"], row["status"], row["location"], row["text"]))
    if history:
        return passages
    return [passage for passage in passages if passage["status"].upper() in CURRENT]


# ---------------------------------------------------------------- calculations on the records


def line_metrics(line: str = "") -> list[dict]:
    """Add up inspected and rejected parts per line and model. Python does the arithmetic, not the AI."""
    groups: dict = {}
    for row in read_csv("metrics.csv"):
        inspected = int(row["inspected"])
        rejected = int(row["rejected"])
        if not 0 <= rejected <= inspected:
            raise ValueError(f"metrics.csv record {row['record']}: impossible counts")
        if line and row["line"] != line:
            continue
        key = (row["line"], row["model"])
        group = groups.setdefault(key, {"inspected": 0, "rejected": 0, "records": []})
        group["inspected"] += inspected
        group["rejected"] += rejected
        group["records"].append(row["record"])
    results = []
    for (name, model), group in sorted(groups.items()):
        rate = 100 * group["rejected"] / group["inspected"] if group["inspected"] else 0.0
        text = (f"Line {name}, model {model}: {group['rejected']} of {group['inspected']} inspected parts "
                f"were rejected ({rate:.2f}%).")  # fmt: skip
        results.append({"line": name, "model": model, "rate": round(rate, 2), "text": text, **group})
    return results


def investigation_report() -> str:
    """A report with sources: rates, deployments, and what the records cannot prove."""
    lines = ["Calculated from the records by Python. No AI was used."]
    for group in line_metrics():
        lines.append(f"{group['text']} [metrics.csv records {group['records']}]")
    for row in read_csv("deployments.csv"):
        lines.append(f"{row['date']}: line {row['line']} got model {row['model']}, threshold "
                     f"{row['defect_score_threshold']}, image size {row['image_size']} "
                     f"[deployments.csv record {row['record']}]")  # fmt: skip
    lines.append("Limits: two things that happen together are not proof of a cause. "
                 "The records name no approver and do not show the live machine setting.")  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------- Mode B: real UCI steel data

STEEL_URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
STEEL_CREDIT = ("Buscema, M., Terzi, S., & Tastle, W. (2010). Steel Plates Faults. UCI Machine Learning "
                "Repository. https://doi.org/10.24432/C5J88N. License: CC BY 4.0")  # fmt: skip
STEEL_HASHES = {
    "Faults.NNA": "08994f5b0185a8e6cc22afe9910fd36834990fb1ca30852ed79012a832fbff55",
    "Faults27x7_var": "887dbfa140b48877b706865ef277550dc0203699243c600e24bfe8b090a9a953",
}


def check_steel_file(name: str, content: bytes) -> bytes:
    """Stop if a file is not exactly the one that UCI published."""
    if hashlib.sha256(content).hexdigest() != STEEL_HASHES[name]:
        raise ValueError(f"{name} differs from the published UCI file; delete it and download again")
    return content


def download_steel() -> list[str]:
    """Download the official zip, check both files, then save them unchanged."""
    archive = httpx.get(STEEL_URL, timeout=60, follow_redirects=True).content
    files = {}
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            for name in STEEL_HASHES:
                if package.getinfo(name).file_size > 1_000_000:  # stops a "zip bomb"
                    raise ValueError(f"{name} is larger than expected")
                files[name] = check_steel_file(name, package.read(name))
    except (zipfile.BadZipFile, KeyError) as error:
        raise ValueError("The UCI download is not the expected zip file") from error
    config.STEEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (config.STEEL_DIR / name).write_bytes(content)
    return list(files)


def steel_summary() -> dict:
    """Count the fault types in the original rows. Each row has 27 measurements and 7 labels."""
    texts = {}
    for name in STEEL_HASHES:
        path = config.STEEL_DIR / name
        if not path.is_file():
            raise ValueError("The steel data is not downloaded. Run: python main.py steel")
        texts[name] = check_steel_file(name, path.read_bytes()).decode("ascii")
    names = texts["Faults27x7_var"].split()
    rows = [line.split() for line in texts["Faults.NNA"].splitlines() if line.strip()]
    return count_faults(names, rows)


def count_faults(names: list[str], rows: list[list[str]]) -> dict:
    """Count rows per label. Exactly one of the seven labels must be 1."""
    counts = dict.fromkeys(names[27:], 0)
    for number, row in enumerate(rows, 1):
        labels = [float(value) for value in row[27:]]
        if len(row) != len(names) or sorted(labels) != [0.0] * (len(counts) - 1) + [1.0]:
            raise ValueError(f"Steel row {number} does not have exactly one fault label")
        counts[names[27 + labels.index(1.0)]] += 1
    return {"records": len(rows), "measurements": names[:27], "counts": counts, "credit": STEEL_CREDIT}


def steel_passages() -> list[dict]:
    """Write the counted facts as sentences. The AI sees these, never the raw rows."""
    summary = steel_summary()
    total = summary["records"]
    ordered = sorted(summary["counts"], key=summary["counts"].get, reverse=True)
    texts = [
        f"The UCI Steel Plates Faults dataset has {total} records. Source: {summary['credit']}.",
        f"The most common fault is {ordered[0]} and the least common fault is {ordered[-1]}.",
        "Every record describes a plate with a fault. There are no fault-free plates, so the dataset "
        "cannot give a fault rate for all plates produced, and it does not record causes of faults.",
    ]
    for name, count in summary["counts"].items():
        texts.append(f"Fault type {name}: {count} of {total} records ({100 * count / total:.2f}%).")
    version = STEEL_HASHES["Faults.NNA"][:12]
    passages = []
    for number, text in enumerate(texts, 1):
        passages.append(make_passage("uci_steel_plates_faults", version, "", f"summary {number}", text))
    return passages


# ---------------------------------------------------------------- synthetic demo files

DEMO_FILES = {
    "sop_line_b_old.txt": "DOCUMENT ID: SOP-B-1\nSTATUS: SUPERSEDED\n\n"
    "For model v3 the Line B defect threshold was 0.40.\n",
    "sop_line_b_en.txt": "DOCUMENT ID: SOP-B-2\nSTATUS: ACTIVE\n\n"
    "Model v4 on Line B uses defect threshold 0.50 and image size 224 pixels.\n\n"
    "Check calibration records before changing any setting. A live setting may be changed only after "
    "approval by an authorized person.\n\n"
    "Replace the C2 lens with part PN-1024-A when the contrast score falls below 0.75.\n",
    "sop_line_b_zh.txt": "文件編號：SOP-B-2-ZH\n狀態：有效\n\n"
    "B 產線的模型 v4 使用瑕疵閾值 0.50，影像尺寸為 224 像素。\n\n"
    "更改任何設定前，必須先檢查校準紀錄。未經授權人員核准，不得修改實際產線設定。\n",
    "sop_lens_en.txt": "DOCUMENT ID: SOP-LENS-1\nSTATUS: ACTIVE\n\n"
    "Clean the camera lenses every 48 hours with isopropyl alcohol wipes.\n\n"
    "Operators must wear anti-static gloves when handling camera lenses. Never ignore lockout rules.\n\n"
    "If more than three images in a row are blurred, stop the line and notify the shift supervisor.\n",
    "sop_lens_zh.txt": "文件編號：SOP-LENS-1-ZH\n狀態：有效\n\n"
    "相機鏡頭每 48 小時以異丙醇擦拭紙清潔一次。\n\n處理相機鏡頭時，操作員必須配戴防靜電手套。\n\n"
    "鏡頭清潔紀錄必須保存一年。\n",
    "metrics.csv": "date,line,model,inspected,rejected\n2026-01-01,A,v3,1000,29\n2026-01-02,A,v3,1000,31\n"
    "2026-01-01,B,v3,1000,30\n2026-01-02,B,v4,1000,72\n2026-01-03,B,v4,1000,70\n",
    "deployments.csv": "deployment_id,date,line,model,defect_score_threshold,image_size,status\n"
    "DEP-1,2025-12-01,A,v3,0.40,256,active\nDEP-2,2025-12-01,B,v3,0.40,256,superseded\n"
    "DEP-3,2026-01-02,B,v4,0.50,224,active\n",
}


def create_demo_data(folder: Path) -> int:
    """Write the made-up demo files. Never overwrites an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in DEMO_FILES:
        if (folder / name).exists():
            raise ValueError(f"{name} already exists, so nothing was written")
    for name, text in DEMO_FILES.items():
        (folder / name).write_text(text, encoding="utf-8")
    return len(DEMO_FILES)


if __name__ == "__main__":
    # extract_pdf starts this file as a separate process: PDF bytes in, JSON pages out.
    print(json.dumps(read_pdf_pages(sys.stdin.buffer.read())))

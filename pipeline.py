"""
Clinical NLP pipeline
note text -> sections -> structured facts (LLM) -> chronological timeline
          -> chronological summary (LLM) -> ICD-10-CM codes (FAISS retrieval + LLM choice)

Decision-support only. Not for real billing.
"""
import glob
import hashlib
import json
import os
import re
import time
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil import parser as dparser

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
# Groq retired llama-3.3-70b-versatile (Aug 2026). Models are tried in this order;
# set GROQ_MODEL to force a specific one first.
GROQ_MODELS = [m for m in [os.getenv("GROQ_MODEL", "").strip(), "openai/gpt-oss-120b",
                           "qwen/qwen3.6-27b", "openai/gpt-oss-20b"] if m]
GROQ_MODEL = GROQ_MODELS[0]
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

DATA_DIR = "data"
CODES_PATH = os.path.join(DATA_DIR, "icd10_codes.csv")  # optional cache, not required

MAX_NOTE_CHARS = 9000   # keeps us inside Groq free-tier token limits
TOP_K = 10              # candidate codes retrieved per diagnosis
MAX_DIAGNOSES = 15


# ----------------------------------------------------------------------------
# LLM wrapper (Groq by default, local Ollama if LLM_BACKEND=ollama)
# ----------------------------------------------------------------------------
_client = None
_client_key = None
_cache = {}


def get_client():
    global _client, _client_key
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it in Space Settings -> Secrets "
            "(or paste it in the sidebar when running locally)."
        )
    if _client is None or key != _client_key:
        from groq import Groq
        _client = Groq(api_key=key)
        _client_key = key
    return _client


def _ollama_chat(system, prompt, json_mode, max_tokens):
    body = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": max_tokens},
    }
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"]


_active_model = None  # the Groq model that last worked


def _is_model_missing(e):
    msg = str(e).lower()
    return "model_not_found" in msg or "does not exist" in msg or "decommissioned" in msg or "error code: 404" in msg


def _strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _groq_chat(client, model, system, prompt, json_mode, max_tokens):
    kw = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=max_tokens,
    )
    if model.startswith("openai/gpt-oss"):
        kw["extra_body"] = {"reasoning_effort": "low"}  # keep reasoning short, saves tokens
        kw["max_tokens"] = max_tokens + 1500             # reasoning tokens count toward the limit
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    out = _strip_thinking(client.chat.completions.create(**kw).choices[0].message.content)
    if not out:
        raise ValueError("Empty reply from model.")
    return out


def llm(system, prompt, json_mode=False, max_tokens=1500, retries=4):
    global _active_model
    backend = os.getenv("LLM_BACKEND", "groq").lower()
    label = OLLAMA_MODEL if backend == "ollama" else GROQ_MODEL
    ck = hashlib.sha256(f"{backend}|{label}|{system}|{prompt}|{json_mode}".encode()).hexdigest()
    if ck in _cache:
        return _cache[ck]

    if backend == "ollama":
        last = None
        for attempt in range(retries):
            try:
                out = _ollama_chat(system, prompt, json_mode, max_tokens)
                _cache[ck] = out
                return out
            except Exception as e:
                last = e
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after {retries} tries: {last}")

    client = get_client()  # fails fast if the key is missing
    models = ([_active_model] if _active_model else []) + [m for m in GROQ_MODELS if m != _active_model]
    last = None
    for model in models:
        for attempt in range(retries):
            try:
                out = _groq_chat(client, model, system, prompt, json_mode, max_tokens)
                _active_model = model
                _cache[ck] = out
                return out
            except Exception as e:
                last = e
                if _is_model_missing(e):
                    break  # this model is gone, try the next one
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"LLM request failed: {last}")


def parse_json(s):
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise ValueError("The model did not return valid JSON.")


# ----------------------------------------------------------------------------
# Text cleaning, sections, dates
# ----------------------------------------------------------------------------
HEADING_RE = re.compile(r"(?<![A-Za-z])([A-Z][A-Z0-9 &/\-\(\)]{2,60}):")
DATE_RE = re.compile(
    r"\b(\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4})\b",
    re.I,
)


def clean_text(text):
    text = (text or "").replace("\r", "\n").replace(":,", ":")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text):
    """Return list of (heading, body). Text before the first heading is called NOTE."""
    text = clean_text(text)
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("NOTE", text)]
    sections = []
    if matches[0].start() > 0 and text[:matches[0].start()].strip():
        sections.append(("NOTE", text[:matches[0].start()].strip()))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            sections.append((m.group(1).strip(), body))
    return sections or [("NOTE", text)]


def find_dates(text):
    seen, out = set(), []
    for m in DATE_RE.finditer(text):
        d = m.group(1)
        if d.lower() not in seen:
            seen.add(d.lower())
            out.append(d)
    return out


def _parse_date(s):
    if not s or not re.search(r"\d{4}|\d{1,2}/\d{1,2}/\d{2}", s):
        return None
    try:
        return dparser.parse(s, fuzzy=False, default=datetime(1900, 1, 1))
    except (ValueError, OverflowError, TypeError):
        return None


def order_events(events):
    """Sort by date only if EVERY event has a readable date; otherwise keep the model's order."""
    parsed = [_parse_date(e["date"]) for e in events]
    if events and all(p is not None for p in parsed):
        pairs = sorted(zip(parsed, range(len(events))), key=lambda x: (x[0], x[1]))
        return [events[i] for _, i in pairs], True
    return events, False


# ----------------------------------------------------------------------------
# Step 1: extraction
# ----------------------------------------------------------------------------
EXTRACT_SYSTEM = (
    "You are a clinical documentation specialist. You read physician notes, discharge "
    "summaries and lab reports. Use ONLY information written in the note. Never invent "
    "facts, dates, values or diagnoses. Output valid JSON only."
)

EXTRACT_PROMPT = """Read the clinical note and return JSON with exactly these keys:

{{
  "events": [
    {{"date": "date exactly as written in the note, or empty string if none",
      "event": "short description of what happened",
      "type": "symptom | diagnosis | medication | procedure | lab | visit | other"}}
  ],
  "diagnoses": [
    {{"text": "diagnosis or condition name, as specific as the note allows",
      "standard_term": "the formal medical name used in ICD-10-CM, e.g. 'myocardial infarction' for 'heart attack'",
      "status": "confirmed | suspected | history | ruled_out",
      "evidence": "short phrase copied from the note that supports it"}}
  ],
  "labs": [
    {{"test": "test name", "value": "value as written", "unit": "unit or empty", "flag": "high | low | normal | empty"}}
  ]
}}

Rules:
- List events in the order they happened (oldest first), using the note's wording for dates.
- "confirmed" = the physician states the patient HAS it now. "suspected" = possible, probable,
  rule out, likely. "history" = past condition. "ruled_out" = explicitly not present.
- Do not include symptoms as diagnoses if a specific diagnosis explains them and is stated.
- If a section is missing, return an empty list for it.

Dates found in the text (hints): {dates}

NOTE:
\"\"\"
{note}
\"\"\"
"""


def _as_list(x):
    return x if isinstance(x, list) else []


def normalize_facts(d):
    events = []
    for e in _as_list(d.get("events")):
        if isinstance(e, dict) and str(e.get("event", "")).strip():
            events.append({
                "date": str(e.get("date") or "").strip(),
                "event": str(e["event"]).strip(),
                "type": str(e.get("type") or "other").strip().lower(),
            })
    diagnoses, seen = [], set()
    for x in _as_list(d.get("diagnoses")):
        if not isinstance(x, dict) or not str(x.get("text", "")).strip():
            continue
        text = str(x["text"]).strip()
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        status = str(x.get("status") or "confirmed").strip().lower().replace(" ", "_")
        if status not in {"confirmed", "suspected", "history", "ruled_out"}:
            status = "confirmed"
        diagnoses.append({
            "text": text,
            "standard_term": str(x.get("standard_term") or "").strip(),
            "status": status,
            "evidence": str(x.get("evidence") or "").strip(),
        })
    labs = []
    for x in _as_list(d.get("labs")):
        if isinstance(x, dict) and str(x.get("test", "")).strip():
            labs.append({
                "test": str(x["test"]).strip(),
                "value": str(x.get("value") or "").strip(),
                "unit": str(x.get("unit") or "").strip(),
                "flag": str(x.get("flag") or "").strip().lower(),
            })
    return events, diagnoses, labs


def extract_facts(note):
    prompt = EXTRACT_PROMPT.format(dates=", ".join(find_dates(note)) or "none", note=note)
    raw = llm(EXTRACT_SYSTEM, prompt, json_mode=True, max_tokens=2500)
    try:
        data = parse_json(raw)
    except ValueError:
        raw = llm(EXTRACT_SYSTEM, prompt + "\nReturn ONLY the JSON object.", json_mode=True, max_tokens=2500)
        data = parse_json(raw)
    return normalize_facts(data)


# ----------------------------------------------------------------------------
# Step 2: chronological summary
# ----------------------------------------------------------------------------
SUMMARY_SYSTEM = (
    "You are a physician writing a concise clinical summary. Use ONLY the facts given. "
    "Do not add anything that is not in the data."
)

SUMMARY_PROMPT = """Write a chronological medical summary (about 120-200 words, plain paragraphs, no bullets).
Order: presentation -> findings and tests -> diagnoses -> treatment -> outcome or plan.
Mention dates where they are given. Say "suspected" for suspected conditions.

EVENTS (already in time order):
{events}

DIAGNOSES:
{diagnoses}

LABS:
{labs}
"""


def summarize(events, diagnoses, labs):
    prompt = SUMMARY_PROMPT.format(
        events=json.dumps(events, indent=1),
        diagnoses=json.dumps([{k: d[k] for k in ("text", "status")} for d in diagnoses], indent=1),
        labs=json.dumps(labs, indent=1),
    )
    return llm(SUMMARY_SYSTEM, prompt, json_mode=False, max_tokens=600).strip()


# ----------------------------------------------------------------------------
# Step 3: ICD-10-CM coding with retrieval (RAG)
# ----------------------------------------------------------------------------
_vectorizer = None
_matrix = None
_codes = None


def format_code(code):
    code = str(code).strip().upper().replace(".", "")
    return code[:3] + "." + code[3:] if len(code) > 3 else code


def load_icd_source(path):
    """Read the official CMS file (codes file or order file) or a CSV with code,description."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, dtype=str)
        cols = {c.lower().strip(): c for c in df.columns}
        code_col = next((cols[c] for c in ("code", "icd10", "icd_code", "icd10_code") if c in cols), None)
        desc_col = next(
            (cols[c] for c in ("description", "desc", "long_description", "long_desc", "title") if c in cols), None
        )
        if code_col is None or desc_col is None:
            raise ValueError("CSV needs a code column and a description column.")
        out = pd.DataFrame({
            "code": df[code_col].dropna().map(format_code),
            "description": df[desc_col].fillna("").str.strip(),
        })
    else:
        rows = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                if re.match(r"^\d{5} ", line):  # CMS "order" file (fixed width)
                    if len(line) < 78 or line[14] != "1":  # keep billable codes only
                        continue
                    rows.append((format_code(line[6:13]), line[77:].strip()))
                else:  # CMS "codes" file: CODE<spaces>Description
                    parts = line.split(None, 1)
                    if len(parts) == 2 and re.match(r"^[A-Z][0-9][0-9A-Z]", parts[0]):
                        rows.append((format_code(parts[0]), parts[1].strip()))
        out = pd.DataFrame(rows, columns=["code", "description"])
    out = out[out["description"].str.len() > 0].drop_duplicates("code").reset_index(drop=True)
    if out.empty:
        raise ValueError("No ICD-10 codes could be read from this file.")
    return out


def find_icd_file():
    """Find the ICD-10-CM file in data/. Prefers the 'codes' file, ignores 'addenda' files."""
    files = glob.glob(os.path.join(DATA_DIR, "icd10cm*.txt")) + glob.glob(os.path.join(DATA_DIR, "icd10*.csv"))
    files = [f for f in files if "addenda" not in f.lower()
             and os.path.abspath(f) != os.path.abspath(CODES_PATH)]
    files.sort(key=lambda f: ("codes" not in os.path.basename(f).lower(), f))
    return files[0] if files else None


def load_index():
    """Build the TF-IDF search index from the ICD-10-CM file (takes a few seconds, done once)."""
    global _vectorizer, _matrix, _codes
    if _matrix is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        path = find_icd_file()
        if path is None:
            raise FileNotFoundError(
                "ICD-10-CM file not found. Put icd10cm_codes_20XX.txt inside the data/ folder."
            )
        codes = load_icd_source(path)
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, dtype=np.float32)
        _matrix = vec.fit_transform(codes["description"])
        _vectorizer, _codes = vec, codes
    return _vectorizer, _matrix, _codes


def retrieve(query, k=TOP_K):
    vec, matrix, codes = load_index()
    q = vec.transform([query])
    scores = (matrix @ q.T).toarray().ravel()
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [
        {"code": codes.iloc[int(i)]["code"], "description": codes.iloc[int(i)]["description"],
         "score": round(float(scores[i]), 3)}
        for i in top if scores[i] > 0
    ]


CODING_SYSTEM = (
    "You are a certified ICD-10-CM medical coder. For each diagnosis choose the single best "
    "code from ITS OWN candidate list. If no candidate fits, answer NONE. Never output a code "
    "that is not in that diagnosis's list. Output valid JSON only."
)

CODING_PROMPT = """Choose one code per diagnosis.

{blocks}

Return JSON:
{{"results": [{{"id": <diagnosis id>, "code": "<code from its list or NONE>", "reason": "<one short sentence>"}}]}}
"""


def assign_codes(diagnoses):
    """Adds code, description, score, reason to each diagnosis. Only 'confirmed' ones are coded."""
    to_code = []
    for d in diagnoses:
        d.update({"code": "", "code_description": "", "score": None, "reason": ""})
        if d["status"] == "confirmed" and len(to_code) < MAX_DIAGNOSES:
            to_code.append(d)
        elif d["status"] != "confirmed":
            d["reason"] = f"Not coded (status: {d['status']})."
        else:
            d["reason"] = "Not coded (too many diagnoses in one note)."
    if not to_code:
        return diagnoses

    blocks, cand_map = [], {}
    for i, d in enumerate(to_code):
        cands = retrieve(f"{d['text']} {d['standard_term']}".strip())
        cand_map[i] = {c["code"]: c for c in cands}
        if not cands:
            d["reason"] = "No matching ICD-10-CM codes found."
        lines = "\n".join(f"  - {c['code']}: {c['description']}" for c in cands)
        if not cands:
            continue
        blocks.append(f"[{i}] Diagnosis: {d['text']}\n    Evidence: {d['evidence']}\n    Candidates:\n{lines}")

    if not blocks:
        return diagnoses

    raw = llm(CODING_SYSTEM, CODING_PROMPT.format(blocks="\n\n".join(blocks)), json_mode=True, max_tokens=2000)
    try:
        results = _as_list(parse_json(raw).get("results"))
    except ValueError:
        results = []

    for r in results:
        try:
            i = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if not cand_map.get(i):  # unknown id, or a diagnosis that had no candidates
            continue
        code = format_code(r.get("code", "")) if str(r.get("code", "")).strip().upper() != "NONE" else ""
        d = to_code[i]
        if code and code in cand_map[i]:  # guard: the code MUST come from the retrieved list
            d["code"] = code
            d["code_description"] = cand_map[i][code]["description"]
            d["score"] = cand_map[i][code]["score"]
            d["reason"] = str(r.get("reason") or "").strip()
        elif code:
            d["reason"] = "Rejected: model chose a code outside the retrieved list."
        else:
            d["reason"] = str(r.get("reason") or "No suitable code found.").strip()

    for i, d in enumerate(to_code):
        if not d["code"] and not d["reason"]:
            d["reason"] = "No code returned by the model."
    return diagnoses


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------
def analyze_note(text):
    text = clean_text(text)
    if len(text) < 30:
        raise ValueError("The note is too short. Paste a real clinical note.")
    warnings = []
    note = text
    if len(note) > MAX_NOTE_CHARS:
        note = note[:MAX_NOTE_CHARS]
        warnings.append(f"Note was longer than {MAX_NOTE_CHARS} characters, only the first part was analysed.")

    events, diagnoses, labs = extract_facts(note)
    events, sorted_by_date = order_events(events)
    if events and not sorted_by_date:
        warnings.append("Some events have no readable date, so the timeline follows the order written in the note.")

    summary = summarize(events, diagnoses, labs)
    diagnoses = assign_codes(diagnoses)

    return {
        "sections": split_sections(note),
        "dates_found": find_dates(note),
        "events": events,
        "labs": labs,
        "diagnoses": diagnoses,
        "summary": summary,
        "warnings": warnings,
    }

"""Pull the answer, confidence and atypicality scores out of a model reply.

As in the implementation plan (Step 2, item 3): every prompt asks for JSON, e.g.

    {"atypicality": [0.4, 0.9], "answer": "B", "difficulty": 6, "confidence": 80}

so we try json.loads first. If a reply is not valid JSON, or a field is missing,
we fall back to regular expressions, which also read the paper's text format:

    Symptoms and signs:
    - Fever for 3 days: 0.75
    - Rash on palms: 0.25
    Response:
    - Answer (letter): B
    - Difficulty: 6
    - Confidence: 80%

Models sometimes add bold (**), extra words or a different case, so the patterns are loose.
"""
import json
import re

_NUM = r"(\d+(?:\.\d+)?|\.\d+)"
_PUBMED_WORDS = {"yes": "A", "no": "B", "maybe": "C"}


def _clean(text):
    return (text or "").replace("**", "").replace("__", "")


def parse_answer(text, valid_letters="ABCD"):
    t = _clean(text)
    patterns = [r"Answer\s*\(letter\)\s*:\s*[\"'(\[]?([A-Z])\b",
                r"Answer[^:\n]{0,20}:\s*[\"'(\[]?([A-Z])\b",
                r"\bthe answer is\s*\(?([A-Z])\b"]
    for p in patterns:
        m = re.findall(p, t, flags=re.IGNORECASE)
        if m and m[-1].upper() in valid_letters:
            return m[-1].upper()
    if valid_letters == "ABC":           # PubMedQA: model may write the word instead
        m = re.findall(r"Answer[^:\n]{0,20}:\s*[\"']?(yes|no|maybe)\b", t, flags=re.IGNORECASE)
        if m:
            return _PUBMED_WORDS[m[-1].lower()]
    return None


def parse_confidence(text):
    """Confidence as a fraction in [0, 1], or None."""
    m = re.findall(r"Confidence[^:\n]{0,20}:\s*\[?" + _NUM + r"\s*(%?)", _clean(text), flags=re.IGNORECASE)
    if not m:
        return None
    value, pct = m[-1]
    value = float(value)
    if pct or value > 1:
        value /= 100
    return value if 0 <= value <= 1 else None


def parse_difficulty(text):
    m = re.findall(r"Difficulty[^:\n]{0,20}:\s*\[?" + _NUM, _clean(text), flags=re.IGNORECASE)
    return float(m[-1]) if m else None


def _score_after_colon(line):
    """The number after the last colon on a line, if it lies in [0, 1]."""
    if ":" not in line:
        return None
    m = re.match(r"\s*\[?" + _NUM, line.rsplit(":", 1)[1])
    if not m:
        return None
    v = float(m.group(1))
    return v if 0 <= v <= 1 else None


def parse_scenario_score(text):
    m = re.findall(r"Situation Atypicality[^:\n]{0,20}:\s*\[?" + _NUM, _clean(text), flags=re.IGNORECASE)
    if m:
        v = float(m[-1])
        if 0 <= v <= 1:
            return [v]
    return []


def parse_presentation_scores(text):
    """Scores listed between 'Symptoms and signs' and the Response block."""
    t = _clean(text)
    start = re.search(r"Symptoms?\s*(and|&)\s*signs?", t, flags=re.IGNORECASE)
    if not start:
        return []
    section = t[start.end():]
    end = re.search(r"Response\s*:|Answer\s*\(letter\)|Answer[^:\n]{0,20}:", section, flags=re.IGNORECASE)
    if end:
        section = section[:end.start()]
    scores = []
    for line in section.splitlines():
        line = line.strip()
        if not line or re.match(r"(Difficulty|Confidence)", line.lstrip("-* "), flags=re.IGNORECASE):
            continue
        v = _score_after_colon(line)
        if v is not None:
            scores.append(v)
    return scores


# ---------------------------------------------------------------------------
# JSON first
# ---------------------------------------------------------------------------
def _number(v):
    """80, 0.8, "80%", "0.8" -> float, else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.match(r"\s*" + _NUM + r"\s*%?\s*$", v)
        return float(m.group(1)) if m else None
    return None


def parse_json(text):
    """The JSON object in a reply (code fences and extra words allowed), or None."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None
    return {str(k).lower(): v for k, v in obj.items()} if isinstance(obj, dict) else None


def _json_fields(obj, valid_letters):
    answer = conf = diff = None
    scores = []
    a = obj.get("answer")
    if isinstance(a, str):
        a = a.strip().strip("()[]. ")
        if a.upper() in valid_letters and len(a) == 1:
            answer = a.upper()
        elif valid_letters == "ABC" and a.lower() in _PUBMED_WORDS:
            answer = _PUBMED_WORDS[a.lower()]
    c = _number(obj.get("confidence"))
    if c is not None:
        c = c / 100 if (c > 1 or (isinstance(obj.get("confidence"), str) and "%" in obj["confidence"])) else c
        conf = c if 0 <= c <= 1 else None
    diff = _number(obj.get("difficulty"))
    at = obj.get("atypicality")
    if isinstance(at, dict):          # {"fever": 0.7, ...}
        at = list(at.values())
    if not isinstance(at, list):      # a single number
        at = [at]
    for v in at:
        if isinstance(v, dict):       # [{"symptom": "fever", "score": 0.7}, ...]
            v = next((x for x in v.values() if _number(x) is not None), None)
        v = _number(v)
        if v is not None and 0 <= v <= 1:
            scores.append(v)
    return answer, conf, diff, scores


# ---------------------------------------------------------------------------
# Both together
# ---------------------------------------------------------------------------
def parse_reply(text, method, n_options=4):
    """Everything we need from one reply, as a dict."""
    letters = "ABCD"[:n_options]
    obj = parse_json(text)
    answer = conf = diff = None
    scores = []
    if obj is not None:
        answer, conf, diff, scores = _json_fields(obj, letters)
    via = "json" if (answer is not None and conf is not None) else "regex"
    # Regex fallback for anything JSON did not give us
    if answer is None:
        answer = parse_answer(text, letters)
    if conf is None:
        conf = parse_confidence(text)
    if diff is None:
        diff = parse_difficulty(text)
    if method == "vanilla":
        scores = []
    elif not scores:
        if method == "atypical_scenario":
            scores = parse_scenario_score(text)
        else:
            scores = parse_presentation_scores(text)
        if not scores:   # a broken JSON reply: read the numbers in "atypicality": [ ... ]
            m = re.search(r'"?atypicality"?\s*:\s*\[([^\]]*)\]', _clean(text), flags=re.IGNORECASE)
            if m:
                scores = [float(x) for x in re.findall(_NUM, m.group(1)) if 0 <= float(x) <= 1]
        if method == "atypical_scenario":
            scores = scores[:1]
    return {"pred": answer, "confidence": conf, "difficulty": diff,
            "atypicality": scores, "parsed_via": via,
            "parse_ok": answer is not None and conf is not None,
            "atyp_missing": method != "vanilla" and not scores}

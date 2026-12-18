"""Live demo: run Vanilla, Atypical Scenario and Atypical Presentations on one CUPCase case,
with or without retrieved textbook passages.

mode="live"    calls the model now (API model or Qwen on the GPU)
mode="replay"  reads the replies saved in Steps 3 and 4 (no calls, works offline)
"""
import concurrent.futures as cf
import html
import json
import math
import re
import time
from pathlib import Path

import pandas as pd

from . import data, llm, parse
from . import retrieve as rt
from .evidence import recalibrate

METHODS = ["vanilla", "atypical_scenario", "atypical_presentations"]
NAMES = {"vanilla": "Vanilla", "atypical_scenario": "Atypical Scenario",
         "atypical_presentations": "Atypical Presentations"}
K = 5
DATASET = "cupcase"


# ---------------------------------------------------------------- finding saved files
# The retriever used for the final Step 4 results (dense MiniLM, options first, from 04_retrieval_fixed).
# Its replies are in outputs/step4_dense_minilm_optfirst/ and their file names carry the same tag.
RETRIEVER = "dense_minilm_optfirst"
RET_STEP = f"step4_{RETRIEVER}"


def find_retrieval_name(dataset=DATASET):
    """Name of the saved retrieval file: the final retriever if it is there."""
    names = [f.stem.split("__", 1)[1] for f in sorted(Path(rt.RETRIEVAL_DIR).glob(f"{dataset}__*.jsonl"))]
    return RETRIEVER if RETRIEVER in names else None


def find_ret_step(model, dataset=DATASET):
    """Step 4 folder with this model's replies with retrieval (final retriever only)."""
    ok = all(llm.output_path(RET_STEP, dataset, m, retrieval=RETRIEVER, model=model).exists() for m in METHODS)
    return RET_STEP if ok else None


# ---------------------------------------------------------------- retrieval
class Passages:
    """Top-5 passages for a case: the saved ones for the 300 CUPCase cases, computed live
    (dense retriever, options first) for a case you type in."""

    def __init__(self, name=None):
        self.name = name or find_retrieval_name()
        self.saved = rt.load_hits(DATASET, self.name, k=K) if self.name else {}
        self._dense, self._corpus = None, None

    @staticmethod
    def query(rec):
        opts = " ".join(f"{k}. {v}" for k, v in rec["options"].items())
        return f"{opts}\n{rec['question']}"         # options first: MiniLM reads only 256 word pieces

    def get(self, rec):
        key = str(rec["id"])
        if key in self.saved:
            return self.saved[key]
        if self._dense is None:
            print("Loading the textbook corpus and dense retriever (first time only) ...")
            self._corpus = rt.load_corpus()
            self._dense = rt.DenseRetriever(self._corpus.contents.tolist(), kind="minilm")
        idx, sc = self._dense.search([self.query(rec)], k=K)
        c = self._corpus
        return [{"doc_id": str(c.id.values[i]), "title": str(c.title.values[i]),
                 "text": str(c.contents.values[i]), "score": float(s)} for i, s in zip(idx[0], sc[0])]


# ---------------------------------------------------------------- one method, one case
def _symptoms(reply):
    """(name, score) pairs from an Atypical Presentations reply, if it used a dict."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        a = json.loads(m.group(0)).get("atypicality") if m else None
    except Exception:
        return []
    if isinstance(a, dict):
        out = []
        for k, v in a.items():
            try:
                out.append((str(k), float(v)))
            except (TypeError, ValueError):
                pass
        return out
    return []


def _finish(rec, method, prompt, reply, usage, seconds, source):
    p = parse.parse_reply(reply, method)
    conf = p.get("confidence")
    atyp = p.get("atypicality") or []
    final = recalibrate(conf, method, atyp) if conf is not None else None
    pred = p.get("pred")
    return {"method": method, "prompt": prompt, "reply": reply, "usage": usage, "seconds": seconds,
            "source": source, "pred": pred, "confidence": conf, "atypicality": atyp,
            "symptoms": _symptoms(reply) if method == "atypical_presentations" else [],
            "final": final, "parse_ok": p.get("parse_ok", False),
            "correct": (pred == rec.get("answer")) if rec.get("answer") else None}


def build(rec, method, hits=None):
    return (rt.evidence_block(hits, K) if hits else "") + data.build_prompt(rec, method)


def run_live(rec, method, spec, hits=None):
    prompt = build(rec, method, hits)
    t0 = time.time()
    reply, usage = llm.ask(prompt, spec["provider"], spec["model"], retries=2)
    return _finish(rec, method, prompt, reply, usage, time.time() - t0, "live")


def run_replay(rec, method, model, step):
    tag = RETRIEVER if step == RET_STEP else "noret"
    path = llm.output_path(step, DATASET, method, retrieval=tag, model=model)
    if not path.exists():
        raise FileNotFoundError(f"no saved replies: {path}")
    row = next((x for x in llm.load_outputs(path) if str(x["id"]) == str(rec["id"])), None)
    if row is None:
        raise KeyError(f"case {rec['id']} not in {path}")
    return _finish(rec, method, None, row["response"],
                   {"in": row.get("tokens_in"), "out": row.get("tokens_out")}, 0.0, f"saved ({step})")


def run_case(rec, spec, retrieval=False, mode="live", passages=None):
    """All three methods on one case. Returns (results by method, passages or None)."""
    hits = passages.get(rec) if retrieval else None
    if mode == "replay":
        step = find_ret_step(spec["model"]) if retrieval else "step3"
        if step is None:
            raise FileNotFoundError("no saved Step 4 replies for this model")
        return {m: run_replay(rec, m, spec["model"], step) for m in METHODS}, hits
    if spec["provider"] in ("openai", "anthropic", "mock"):      # API calls: run the three at once
        with cf.ThreadPoolExecutor(3) as ex:
            futs = {m: ex.submit(run_live, rec, m, spec, hits) for m in METHODS}
            return {m: f.result() for m, f in futs.items()}, hits
    return {m: run_live(rec, m, spec, hits) for m in METHODS}, hits   # local GPU: one at a time


# ---------------------------------------------------------------- display
CSS = """
<style>
.dm{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#1f2328;background:#fff;padding:14px;border-radius:10px;border:1px solid #d0d7de}
.dm h3{margin:0 0 6px 0;font-size:17px}.dm .sub{color:#57606a;font-size:13px}
.dm .case{font-size:13px;line-height:1.45;margin:8px 0;max-height:150px;overflow:auto;background:#f6f8fa;padding:8px 10px;border-radius:6px}
.dm .opts{font-size:13px;margin:6px 0 12px 0}.dm .opts div{padding:2px 0}
.dm .gold{font-weight:600;color:#1a7f37}
.dm .row{display:flex;gap:12px;flex-wrap:wrap}
.dm .card{flex:1 1 200px;min-width:0;border:1px solid #d0d7de;border-radius:8px;padding:10px 12px;background:#fff}
.dm .card h4{margin:0 0 8px 0;font-size:15px}
.dm .ans{font-size:14px;margin-bottom:8px}
.dm .ok{background:#dafbe1;color:#1a7f37;border-radius:10px;padding:1px 8px;font-size:12px;font-weight:600}
.dm .bad{background:#ffebe9;color:#cf222e;border-radius:10px;padding:1px 8px;font-size:12px;font-weight:600}
.dm .lbl{font-size:12px;color:#57606a;margin-top:6px}
.dm .bar{height:14px;background:#eaeef2;border-radius:7px;overflow:hidden;margin-top:2px}
.dm .fill{height:100%;border-radius:7px}
.dm .val{font-size:12px;font-weight:600;float:right}
.dm .formula{font-family:ui-monospace,Menlo,monospace;font-size:12px;background:#f6f8fa;padding:4px 6px;border-radius:4px;margin-top:8px}
.dm table{font-size:12px !important;border-collapse:collapse !important;width:100%;margin:6px 0 0 0 !important;border:none !important}
.dm td,.dm th{padding:2px 6px !important;border:none !important;border-bottom:1px solid #eaeef2 !important;line-height:1.3 !important;background:transparent !important}
.dm details{margin-top:10px;font-size:13px}.dm summary{cursor:pointer;color:#0969da}
.dm .psg{font-size:12px;background:#f6f8fa;padding:6px 8px;border-radius:6px;margin:6px 0}
.dm .hit{background:#fff8c5}
.dm .sum td,.dm .sum th{padding:3px 8px !important;text-align:left;font-size:13px !important}
</style>
"""


def _bar(label, v, color):
    if v is None:
        return f'<div class="lbl">{label} <span class="val">n/a</span></div>'
    return (f'<div class="lbl">{label} <span class="val">{v:.0%}</span></div>'
            f'<div class="bar"><div class="fill" style="width:{max(v,0)*100:.0f}%;background:{color}"></div></div>')


def _score_color(a):
    return "#cf222e" if a < 0.4 else ("#9a6700" if a < 0.7 else "#1a7f37")


def _card(rec, r):
    m = r["method"]
    opt = rec["options"].get(r["pred"], "?") if r["pred"] else "?"
    badge = "" if r["correct"] is None else ('<span class="ok">correct</span>' if r["correct"]
                                             else '<span class="bad">wrong</span>')
    h = [f'<div class="card"><h4>{NAMES[m]}</h4>',
         f'<div class="ans"><b>{html.escape(str(r["pred"]))}.</b> {html.escape(opt)} {badge}</div>']
    if not r["parse_ok"]:
        h.append('<div class="bad">reply could not be read</div>')
    h.append(_bar("Stated confidence", r["confidence"], "#8c959f"))
    if m != "vanilla":
        h.append(_bar("After recalibration", r["final"], "#0969da"))
        a = r["atypicality"] or [1.0]
        if r["confidence"] is not None:
            factor = sum(math.exp(x - 1) for x in a) / len(a)
            if m == "atypical_scenario":
                f = f"{r['confidence']:.2f} × e^({a[0]:.2f}−1) = {r['confidence']:.2f} × {factor:.2f} = {r['final']:.2f}"
            else:
                f = f"{r['confidence']:.2f} × mean e^(A−1) over {len(a)} = {r['confidence']:.2f} × {factor:.2f} = {r['final']:.2f}"
            h.append(f'<div class="formula">{f}</div>')
        if m == "atypical_scenario" and r["atypicality"]:
            s = r["atypicality"][0]
            h.append(f'<div class="lbl">Scenario score: <b style="color:{_score_color(s)}">{s:.2f}</b> '
                     f'(0 = highly atypical, 1 = typical)</div>')
        if m == "atypical_presentations":
            rows = r["symptoms"] or [(f"sign {i+1}", x) for i, x in enumerate(r["atypicality"])]
            if rows:
                body = "".join(f'<tr><td>{html.escape(n[:60])}</td><td style="text-align:right;color:{_score_color(x)}">'
                               f'<b>{x:.2f}</b></td></tr>' for n, x in rows[:10])
                more = f'<tr><td colspan=2 class="sub">… and {len(rows)-10} more</td></tr>' if len(rows) > 10 else ""
                h.append(f'<div class="lbl">Symptom and sign scores (1 = typical)</div><table>{body}{more}</table>')
            else:
                h.append('<div class="lbl">No symptom scores in the reply: A = 1, confidence unchanged</div>')
    t = f'{r["seconds"]:.1f} s' if r["source"] == "live" else r["source"]
    h.append(f'<details><summary>Raw reply ({t})</summary><div class="psg">{html.escape(r["reply"] or "")}</div></details>')
    h.append("</div>")
    return "".join(h)


def render(rec, results, hits=None, model="", show_case=True):
    gold = rec.get("answer")
    opts = "".join(f'<div class="{"gold" if k == gold else ""}">{k}. {html.escape(v)}'
                   f'{" ✓ correct answer" if k == gold else ""}</div>' for k, v in rec["options"].items())
    words = len(rec["question"].split())
    h = [CSS, '<div class="dm">',
         f'<h3>Case {html.escape(str(rec["id"]))}</h3>',
         f'<div class="sub">{words} words · model: {html.escape(model)} · '
         f'{"with retrieval (top 5 textbook passages)" if hits else "no retrieval"}</div>',
         (f'<div class="case">{html.escape(rec["question"])}</div>'
          f'<div class="opts"><b>What is the most likely final diagnosis?</b>{opts}</div>') if show_case else
         '<div style="height:8px"></div>',
         '<div class="row">', "".join(_card(rec, results[m]) for m in METHODS), "</div>"]

    # summary table
    rows = []
    for m in METHODS:
        r = results[m]
        ok = "" if r["correct"] is None else ("✓" if r["correct"] else "✗")
        fin = r["final"] if m != "vanilla" else r["confidence"]
        st = "" if r["confidence"] is None else f'{r["confidence"]:.0%}'
        fn = "" if fin is None else f"{fin:.0%}"
        rows.append(f'<tr><td>{NAMES[m]}</td><td>{r["pred"]} {ok}</td><td>{st}</td><td>{fn}</td></tr>')
    h.append('<details open><summary>Summary</summary><table class="sum"><tr><th>Method</th><th>Answer</th>'
             '<th>Stated</th><th>Final confidence</th></tr>' + "".join(rows) + "</table></details>")

    if hits:
        chosen = {results[m]["pred"] for m in METHODS if results[m]["pred"] in rec["options"]}
        ps = []
        for i, p in enumerate(hits[:K], 1):
            tags = [k for k in sorted(chosen) if rt.mentions(rec["options"][k], p["text"], "content")]
            tag = f' <span class="hit">mentions option {", ".join(tags)}</span>' if tags else ""
            ps.append(f'<div class="psg"><b>Passage {i}</b> ({html.escape(p.get("title", ""))}, score {p["score"]:.2f}){tag}<br>'
                      f'{html.escape(p["text"][:700])}{" …" if len(p["text"]) > 700 else ""}</div>')
        h.append(f'<details><summary>Retrieved passages ({len(hits[:K])})</summary>{"".join(ps)}</details>')
    h.append("</div>")
    return "".join(h)


# ---------------------------------------------------------------- picking good cases to show
def showcase(results_df, n=3):
    """Cases worth showing, from saved Step 3 results (columns id, method, pred, correct,
    confidence, conf_final). Two stories:
      helps: Vanilla was wrong and very sure; an atypical method lowered confidence a lot
      hurts: the answer was right, but the penalty pushed confidence far down (the CUPCase story)"""
    df = results_df[results_df.parse_ok.astype(bool)]
    v = df[df.method == "vanilla"].set_index("id")
    out = []
    for m in ["atypical_scenario", "atypical_presentations"]:
        a = df[df.method == m].set_index("id")
        j = a.join(v[["correct", "confidence"]], rsuffix="_van", how="inner")
        j["drop"] = j.confidence - j.conf_final
        helps = j[(~j.correct.astype(bool)) & (~j.correct_van.astype(bool)) & (j.confidence_van >= 0.8)]
        hurts = j[j.correct.astype(bool) & (j.conf_final <= 0.6)]
        for story, g in [("penalty helps (wrong answer, confidence lowered)", helps),
                         ("penalty hurts (right answer, confidence cut)", hurts)]:
            for i, r in g.sort_values("drop", ascending=False).head(n).iterrows():
                out.append({"story": story, "method": NAMES[m], "id": i, "answer": r.pred,
                            "correct": bool(r.correct), "stated": round(r.confidence, 2),
                            "final": round(r.conf_final, 2)})
    return pd.DataFrame(out)

"""Web interface for the live demo (Gradio).

    from src.demo_app import build_app
    app = build_app(MODELS)                # MODELS: {label: {"provider": ..., "model": ...}}
    app.queue().launch(share=True)         # share=True gives a public link for the projector

All model calls, retrieval and drawing come from src/demo.py, so the app and the notebook
demo always show the same thing.
"""
import html
import random
import time

import gradio as gr
import pandas as pd

from . import analysis, data, demo

_GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

INTRO = """
<div style="font-family:system-ui,sans-serif;line-height:1.45">
<h1 style="margin:0 0 4px 0;font-size:24px">Is the model as sure as it should be?</h1>
<div style="color:#57606a;font-size:14px">
Atypicality recalibration on uncommon patient cases (CUPCase), with optional textbook retrieval.
The model gives an answer and a confidence <i>C</i>; the atypical methods also score how typical the case
looks (<i>A</i>: 0 = highly atypical, 1 = typical), and confidence becomes
<b>C × mean e<sup>A−1</sup></b>. A fully atypical case keeps only 37% of its confidence.
</div></div>
"""

EMPTY = ('<div style="font-family:system-ui;color:#57606a;padding:40px;text-align:center;'
         'border:1px dashed #d0d7de;border-radius:10px">Choose a case and press <b>Run</b>.</div>')


def _case_preview(rec, reveal=False):
    opts = "".join(
        f'<div style="padding:2px 0;{"color:#1a7f37;font-weight:600" if reveal and k == rec.get("answer") else ""}">'
        f'{k}. {html.escape(v)}{" ✓" if reveal and k == rec.get("answer") else ""}</div>'
        for k, v in rec["options"].items())
    return (demo.CSS + '<div class="dm">'
            f'<h3>Case {html.escape(str(rec["id"]))}</h3>'
            f'<div class="sub">{len(rec["question"].split())} words</div>'
            f'<div class="case" style="max-height:260px">{html.escape(rec["question"])}</div>'
            f'<div class="opts"><b>What is the most likely final diagnosis?</b>{opts}</div></div>')


def _compare_table(rec, a, b):
    rows = []
    for m in demo.METHODS:
        x, y = a[m], b[m]
        fx = x["final"] if m != "vanilla" else x["confidence"]
        fy = y["final"] if m != "vanilla" else y["confidence"]
        mark = lambda r: "" if r["correct"] is None else (" ✓" if r["correct"] else " ✗")
        pct = lambda v: "n/a" if v is None else f"{v:.0%}"
        changed = ' style="background:#fff8c5"' if x["pred"] != y["pred"] else ""
        rows.append(f'<tr{changed}><td>{demo.NAMES[m]}</td><td>{x["pred"]}{mark(x)}</td><td>{pct(fx)}</td>'
                    f'<td>{y["pred"]}{mark(y)}</td><td>{pct(fy)}</td></tr>')
    return (demo.CSS + '<div class="dm"><h3>With vs. without retrieval</h3>'
            '<div class="sub">Highlighted rows: the passages changed the answer.</div>'
            '<table class="sum"><tr><th>Method</th><th>Answer, no retrieval</th><th>Final conf.</th>'
            '<th>Answer, with retrieval</th><th>Final conf.</th></tr>' + "".join(rows) + "</table></div>")


def build_app(models, passages=None, showcase_model=None, title="Atypicality recalibration demo"):
    cup = data.load_subset("cupcase")
    for r in cup:
        r.setdefault("dataset", "cupcase")
    cases = {str(r["id"]): r for r in cup}
    passages = passages or demo.Passages()

    # suggested cases from saved Step 3 replies
    showcase_model = showcase_model or next(iter(models))
    try:
        saved = analysis.load_results("step3", ["cupcase"], demo.METHODS, model=models[showcase_model]["model"])
        picks = demo.showcase(saved, n=3)
    except Exception:
        picks = pd.DataFrame(columns=["story", "method", "id", "answer", "correct", "stated", "final"])
    starred = [str(i) for i in picks["id"].unique()] if len(picks) else []

    def label(k):
        t = " ".join(cases[k]["question"].split())
        return f'{"★ " if k in starred else ""}{k} · {t[:80]}…'
    order = starred + [k for k in cases if k not in starred]
    choices = [(label(k), k) for k in order]

    # ------------------------------------------------------------ callbacks
    def own_case(text, a, b, c, d, gold):
        opts = {"A": a.strip(), "B": b.strip(), "C": c.strip(), "D": d.strip()}
        if not text.strip() or not all(opts.values()):
            raise gr.Error("Fill in the case text and all four options.")
        g = gold if gold in opts else None
        return {"id": "custom", "dataset": "cupcase", "question": text.strip(), "options": opts,
                "answer": g, "answer_text": opts.get(g, "")}

    def preview(cid, reveal):
        return _case_preview(cases[cid], reveal) if cid in cases else EMPTY

    def random_case():
        return random.choice(list(cases))

    def run(cid, use_own, text, a, b, c, d, gold, model, mode, retrieval, compare, progress=gr.Progress()):
        rec = own_case(text, a, b, c, d, gold) if use_own else cases.get(cid)
        if rec is None:
            raise gr.Error("Choose a case first.")
        mode = mode.lower()
        if mode == "replay" and rec["id"] == "custom":
            raise gr.Error("Replay only works for the 300 saved cases. Switch to Live for your own case.")
        spec = models[model]
        t0 = time.time()
        try:
            if compare:
                progress(0.1, desc="Running without retrieval")
                r0, _ = demo.run_case(rec, spec, retrieval=False, mode=mode, passages=passages)
                progress(0.55, desc="Running with retrieval")
                r1, h1 = demo.run_case(rec, spec, retrieval=True, mode=mode, passages=passages)
                out = (_compare_table(rec, r0, r1)
                       + "<div style='height:12px'></div>" + demo.render(rec, r0, None, model=model, show_case=False)
                       + "<div style='height:12px'></div>" + demo.render(rec, r1, h1, model=model, show_case=False))
            else:
                progress(0.2, desc="Asking the model" if mode == "live" else "Reading saved replies")
                res, hits = demo.run_case(rec, spec, retrieval=retrieval, mode=mode, passages=passages)
                out = demo.render(rec, res, hits, model=model, show_case=False)
        except gr.Error:
            raise
        except Exception as e:
            tip = " Switch Mode to Replay to show the saved replies." if mode == "live" else ""
            raise gr.Error(f"{type(e).__name__}: {str(e)[:300]}.{tip}")
        src = "live call" if mode == "live" else "saved replies"
        status = f"Done in {time.time() - t0:.1f} s · {model} · {src}" + (
            " · with and without retrieval" if compare else (" · with retrieval" if retrieval else ""))
        return out, status, _case_preview(rec, reveal=True)

    # ------------------------------------------------------------ layout
    theme = gr.themes.Soft(primary_hue="blue")
    kw = {} if _GRADIO_6 else {"theme": theme}
    with gr.Blocks(title=title, **kw) as app:
        gr.HTML(INTRO)
        with gr.Row():
            with gr.Column(scale=1, min_width=330):
                with gr.Group():
                    case_dd = gr.Dropdown(choices=choices, value=order[0], label="CUPCase case (★ = suggested)",
                                          filterable=True)
                    with gr.Row():
                        rand_btn = gr.Button("🎲 Random case", size="sm")
                        reveal = gr.Checkbox(value=False, label="Reveal correct answer in preview")
                with gr.Accordion("Your own case", open=False):
                    use_own = gr.Checkbox(value=False, label="Use my own case instead")
                    own_text = gr.Textbox(lines=6, label="Case presentation", placeholder="Paste a case here")
                    own_opts = [gr.Textbox(label=f"Option {k}") for k in "ABCD"]
                    own_gold = gr.Dropdown(choices=["unknown", "A", "B", "C", "D"], value="unknown",
                                           label="Correct answer (optional)")
                with gr.Group():
                    model_dd = gr.Dropdown(choices=list(models), value=next(iter(models)), label="Model")
                    mode_rb = gr.Radio(["Live", "Replay"], value="Live", label="Mode",
                                       info="Live calls the model now. Replay shows saved replies (no key or GPU).")
                    ret_cb = gr.Checkbox(value=False, label="Add retrieval (top 5 textbook passages)")
                    cmp_cb = gr.Checkbox(value=False, label="Compare with and without retrieval")
                run_btn = gr.Button("▶ Run all three methods", variant="primary", size="lg")
                status = gr.Markdown("")
                if len(picks):
                    with gr.Accordion("Suggested cases", open=False):
                        gr.Markdown("**penalty helps**: wrong answer, confidence lowered. "
                                    "**penalty hurts**: right answer, confidence cut (our CUPCase finding).")
                        gr.Dataframe(picks, interactive=False, wrap=True)
            with gr.Column(scale=2):
                case_view = gr.HTML(preview(order[0], False))
                result = gr.HTML(EMPTY)

        case_dd.change(preview, [case_dd, reveal], case_view)
        reveal.change(preview, [case_dd, reveal], case_view)
        rand_btn.click(random_case, None, case_dd)
        inputs = [case_dd, use_own, own_text, *own_opts, own_gold, model_dd, mode_rb, ret_cb, cmp_cb]
        run_btn.click(run, inputs, [result, status, case_view])
    app._demo_theme = theme
    return app


def launch(app, share=True, **kwargs):
    """Start the app; works with Gradio 4, 5 and 6. share=True prints a public link."""
    if _GRADIO_6:
        kwargs.setdefault("theme", getattr(app, "_demo_theme", None))
    return app.queue().launch(share=share, **kwargs)

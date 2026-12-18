"""Two extra analyses for the final report (professor's comments).

1. Why retrieval does not help: split questions by whether the top-5 dense passages contain the
   correct answer, and look at the overconfident errors (where calibration fails).
2. Practical value of calibration: keep only answers whose confidence is above a threshold and
   measure accuracy (precision) and coverage of the kept answers, before vs after recalibration.

Uses the saved replies and retrieval files only (no model calls).
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src import analysis, data, retrieve as rt  # noqa: E402

MODELS = {"Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct", "GPT-4.1 mini": "gpt-4.1-mini",
          "GPT-4o mini": "gpt-4o-mini"}
METHODS = ["vanilla", "atypical_scenario", "atypical_presentations"]
MNAME = {"vanilla": "Vanilla", "atypical_scenario": "Scenario", "atypical_presentations": "Presentations"}
DNAME = {"medqa": "MedQA", "medmcqa": "MedMCQA", "pubmedqa": "PubMedQA", "cupcase": "CUPCase"}
RET = "dense_minilm_optfirst"
STEP_NORET = {"medqa": "step2", "medmcqa": "step2", "pubmedqa": "step2", "cupcase": "step3"}


def load(dataset, model, retrieval):
    step = f"step4_{RET}" if retrieval else STEP_NORET[dataset]
    df = analysis.load_results(step, [dataset], METHODS, retrieval=RET if retrieval else "noret", model=model)
    keep = analysis.common_ids(df)                      # same questions in all three methods
    df = df[[(d, i) in keep for d, i in zip(df.dataset, df.id)]]
    return df


# ------------------------------------------------------------------ 1. retrieval diagnostic
def passage_flags(dataset):
    recs = {str(r["id"]): r for r in data.load_subset(dataset)}
    hits = rt.load_hits(dataset, RET, k=5)
    rule = rt.MATCH_RULE.get(dataset, "exact")
    out = {}
    for qid, rec in recs.items():
        ps = [h["text"] for h in hits[qid]]
        gold = rec["options"][rec["answer"]]
        g = any(rt.mentions(gold, p, rule) for p in ps)
        w = any(rt.mentions(v, p, rule) for k, v in rec["options"].items() if k != rec["answer"] for p in ps)
        out[qid] = {"gold_in": g, "wrong_in": w, "clean_hit": g and not w}
    return out


def retrieval_diagnostic():
    rows = []
    for ds in ["medqa", "medmcqa", "cupcase"]:
        flags = passage_flags(ds)
        for mname, mid in MODELS.items():
            a = load(ds, mid, False)
            b = load(ds, mid, True)
            a = a[a.method == "vanilla"].set_index("id")
            b = b[b.method == "vanilla"].set_index("id")
            ids = a.index.intersection(b.index)
            t = pd.DataFrame({"correct_no": a.loc[ids, "correct"], "correct_ret": b.loc[ids, "correct"],
                              "conf_no": a.loc[ids, "conf_final"]})
            f = pd.DataFrame([flags[str(i)] for i in ids], index=ids)
            t = t.join(f)
            over = t[(~t.correct_no) & (t.conf_no >= 0.8)]          # overconfident errors
            right = t[t.correct_no]
            clean = t[t.clean_hit]
            miss = t[~t.gold_in]
            rows.append({
                "Model": mname, "Dataset": DNAME[ds], "n": len(t),
                "Recall@5, all": t.gold_in.mean(),
                "Recall@5, right answers": right.gold_in.mean(),
                "Overconfident errors (n)": len(over),
                "Recall@5, overconfident errors": over.gold_in.mean() if len(over) else np.nan,
                "Wrong option in passages, overconfident errors": over.wrong_in.mean() if len(over) else np.nan,
                "Clean hits (share)": t.clean_hit.mean(),
                "Clean hits (n)": len(clean),
                "Acc. clean hits, no ret": clean.correct_no.mean() if len(clean) else np.nan,
                "Acc. clean hits, ret": clean.correct_ret.mean() if len(clean) else np.nan,
                "Acc. misses, no ret": miss.correct_no.mean(),
                "Acc. misses, ret": miss.correct_ret.mean(),
                "Overconf. errors fixed by retrieval": over.correct_ret.mean() if len(over) else np.nan,
                "Overconf. errors fixed, when gold in passages": over[over.gold_in].correct_ret.mean() if over.gold_in.any() else np.nan,
                "Overconf. errors fixed, when gold not in passages": over[~over.gold_in].correct_ret.mean() if (~over.gold_in).any() else np.nan,
                "n overconf. errors with gold in passages": int(over.gold_in.sum()),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. selective prediction
def top_fraction_acc(conf, corr, frac):
    """Accuracy of the most confident `frac` of answers, ties at the cut-off shared fairly."""
    n_keep = frac * len(conf)
    total, kept = 0.0, 0.0
    for c in sorted(set(conf), reverse=True):
        grp = corr[conf == c]
        take = min(len(grp), n_keep - kept)
        if take <= 0:
            break
        total += take * grp.mean()
        kept += take
    return total / kept

def selective(thresholds=(0.7, 0.8, 0.9)):
    rows = []
    for ds in ["medqa", "medmcqa", "pubmedqa", "cupcase"]:
        for mname, mid in MODELS.items():
            df = load(ds, mid, False)
            for m in METHODS:
                g = df[df.method == m]
                conf, corr = g.conf_final.values, g.correct.values.astype(float)
                row = {"Model": mname, "Dataset": DNAME[ds], "Method": MNAME[m], "n": len(g),
                       "Acc. all": corr.mean()}
                for th in thresholds:
                    keep = conf >= th
                    row[f"Coverage @{th}"] = keep.mean()
                    row[f"Acc. kept @{th}"] = corr[keep].mean() if keep.any() else np.nan
                # fixed coverage: keep the most confident half; answers tied at the cut-off are
                # kept in proportion (expected accuracy under random tie-breaking)
                row["Acc. top 50%"] = top_fraction_acc(conf, corr, 0.5)
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40)
    d = retrieval_diagnostic()
    s = selective()
    d.to_csv("results/comment3_retrieval_diagnostic.csv", index=False)
    s.to_csv("results/comment4_selective_prediction.csv", index=False)
    print(d.round(3).to_string(index=False))
    print()
    print(s.round(3).to_string(index=False))

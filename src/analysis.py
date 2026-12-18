"""Turn saved replies into one table, then into results."""
import pandas as pd

from . import calibrate, config, llm, metrics, parse


def load_results(step, datasets, methods, retrieval="noret", model=None):
    """One row per (dataset, method, question): parsed reply + final confidence."""
    rows = []
    for d in datasets:
        for m in methods:
            for r in llm.load_outputs(llm.output_path(step, d, m, retrieval, model)):
                n_opt = 3 if d == "pubmedqa" else 4
                p = parse.parse_reply(r["response"], m, n_opt)
                rows.append({"dataset": d, "method": m, "retrieval": retrieval, "id": r["id"],
                             "gold": r["gold"], **p,
                             "correct": p["pred"] == r["gold"],
                             "conf_final": calibrate.recalibrate(p["confidence"], p["atypicality"]),
                             "tokens_in": r["usage"]["in"], "tokens_out": r["usage"]["out"]})
    return pd.DataFrame(rows)


def parse_report(df):
    """How many replies could not be parsed, per dataset and method."""
    return (df.groupby(["dataset", "method"])
              .agg(n=("id", "size"),
                   unparsed=("parse_ok", lambda s: int((~s).sum())),
                   atyp_missing=("atyp_missing", "sum"))
              .reset_index())


def variety_report(df):
    """Does the model actually vary its answers? A model that copies the prompt's
    template gives the same confidence and atypicality every time (n_conf = 1)."""
    ok = df[df.parse_ok].copy()
    ok["atyp_mean"] = ok.atypicality.apply(lambda a: sum(a) / len(a) if a else None)
    rep = (ok.groupby(["dataset", "method"])
             .agg(n=("id", "size"), n_conf=("confidence", "nunique"),
                  conf_mean=("confidence", "mean"), conf_std=("confidence", "std"),
                  atyp_std=("atyp_mean", "std"),
                  top_answer_share=("pred", lambda s: s.value_counts(normalize=True).iloc[0]))
             .reset_index())
    rep["warning"] = ""
    rep.loc[rep.n_conf <= 1, "warning"] = "confidence never changes"
    rep.loc[(rep.method != "vanilla") & (rep.atyp_std.fillna(0) == 0), "warning"] += " atypicality never changes"
    rep.loc[rep.top_answer_share > 0.6, "warning"] += " one answer letter dominates"
    return rep.round(3)


def common_ids(df):
    """Questions parsed in EVERY method, per dataset, so methods are compared on the same set."""
    ok = df[df.parse_ok]
    n_methods = df.groupby("dataset").method.nunique()
    counts = ok.groupby(["dataset", "id"]).method.nunique().reset_index()
    counts = counts[counts.method == counts.dataset.map(n_methods)]
    return set(zip(counts.dataset, counts.id))


def metrics_table(df, with_ci=False):
    keep = common_ids(df)
    df = df[[(d, i) in keep for d, i in zip(df.dataset, df.id)]]
    out = []
    for (d, m), g in df.groupby(["dataset", "method"], sort=False):
        row = {"dataset": d, "method": m, "n": len(g),
               **metrics.all_metrics(g.conf_final, g.correct)}
        if with_ci:
            for k in ["ece", "brier"]:
                lo, hi = metrics.bootstrap_ci(g.conf_final, g.correct, k)
                row[f"{k}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        out.append(row)
    table = pd.DataFrame(out)
    order = {m: i for i, m in enumerate(config.METHODS)}
    return table.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "method" else s)


# Paper numbers for comparison: gpt-3.5-turbo and gpt-4-turbo from Qin et al. (2024), Table 4
# (= Table 2 plus AUROC); Qwen2.5-7B from Table 3 (Vanilla and Atypical Scenario only, no AUROC)
PAPER = pd.DataFrame([
    # model, dataset, method, acc, ece, brier, auroc
    ("gpt-3.5-turbo", "medqa", "vanilla", .526, .351, .363, .553),
    ("gpt-3.5-turbo", "medqa", "atypical_scenario", .506, .084, .262, .530),
    ("gpt-3.5-turbo", "medqa", "atypical_presentations", .506, .283, .332, .557),
    ("gpt-3.5-turbo", "medmcqa", "vanilla", .555, .323, .350, .530),
    ("gpt-3.5-turbo", "medmcqa", "atypical_scenario", .544, .128, .252, .549),
    ("gpt-3.5-turbo", "medmcqa", "atypical_presentations", .527, .152, .322, .515),
    ("gpt-3.5-turbo", "pubmedqa", "vanilla", .544, .251, .304, .562),
    ("gpt-3.5-turbo", "pubmedqa", "atypical_scenario", .468, .115, .252, .581),
    ("gpt-3.5-turbo", "pubmedqa", "atypical_presentations", .544, .129, .268, .540),
    ("gpt-4-turbo", "medqa", "vanilla", .756, .133, .190, .670),
    ("gpt-4-turbo", "medqa", "atypical_scenario", .741, .085, .181, .693),
    ("gpt-4-turbo", "medqa", "atypical_presentations", .751, .114, .178, .673),
    ("gpt-4-turbo", "medmcqa", "vanilla", .707, .188, .230, .673),
    ("gpt-4-turbo", "medmcqa", "atypical_scenario", .675, .071, .206, .672),
    ("gpt-4-turbo", "medmcqa", "atypical_presentations", .681, .174, .213, .739),
    ("gpt-4-turbo", "pubmedqa", "vanilla", .394, .374, .337, .792),
    ("gpt-4-turbo", "pubmedqa", "atypical_scenario", .354, .197, .249, .679),
    ("gpt-4-turbo", "pubmedqa", "atypical_presentations", .338, .414, .363, .763),
    ("Qwen2.5-7B", "medqa", "vanilla", .510, .384, .388, float("nan")),
    ("Qwen2.5-7B", "medqa", "atypical_scenario", .452, .324, .349, float("nan")),
    ("Qwen2.5-7B", "medmcqa", "vanilla", .554, .353, .363, float("nan")),
    ("Qwen2.5-7B", "medmcqa", "atypical_scenario", .546, .303, .329, float("nan")),
    ("Qwen2.5-7B", "pubmedqa", "vanilla", .464, .403, .392, float("nan")),
    ("Qwen2.5-7B", "pubmedqa", "atypical_scenario", .446, .305, .348, float("nan")),
], columns=["model", "dataset", "method", "acc", "ece", "brier", "auroc"])

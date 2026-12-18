"""
Build 300-question subsets of MedQA, MedMCQA, PubMedQA and CUPCase from
exact, pinned data links.

    pip install datasets huggingface_hub     # needed for MedQA and CUPCase (Hugging Face)
    python load_data.py                      # all four   (run from the Data/ folder)
    python load_data.py --skip-cupcase
    python load_data.py --cupcase-revision <commit_sha> --medqa-revision <commit_sha>

Sources follow the implementation plan (Step 1):
    MedQA     GBaker/MedQA-USMLE-4-options-hf, dev split (1,272)     [Hugging Face]
    MedMCQA   validation/dev split (4,183), via MIRAGE               [GitHub, pinned]
    PubMedQA  PQA-L standard 500 test split, via MIRAGE + abstracts  [GitHub, pinned]
    CUPCase   ofir408/CupCase, all 3,562 cases                       [Hugging Face]

Outputs (in --out, default ./subsets):
    medqa_300.jsonl  medmcqa_300.jsonl  pubmedqa_300.jsonl  cupcase_300.jsonl
    manifest.json    exact URLs, commits, checksums, counts, seed

Raw downloads are cached in --raw (default ./raw).
"""
import argparse, hashlib, json, os, random, sys, urllib.error, urllib.request
from datetime import datetime, timezone

SEED = 42
N = 300

# ---------------------------------------------------------------------------
# Exact data links. GitHub files are pinned to a commit and checked by SHA-256,
# so a change upstream cannot silently change your subsets.
# ---------------------------------------------------------------------------
SOURCES = {
    "mirage": {
        # MIRAGE benchmark (Xiong et al., 2024; MedRAG). Holds MedQA-USMLE test
        # (1,273), MedMCQA dev (4,183) and PubMedQA PQA-L test split (500).
        # We use it for MedMCQA and PubMedQA only; MedQA comes from the dev split
        # (below), as in the plan and as in Qin et al. (2024), Table 4 (n = 1,272).
        "url": "https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/"
               "392943af99cd94cafd50a0de2e7fca24bbf65494/benchmark.json",
        "repo": "https://github.com/Teddy-XiongGZ/MIRAGE",
        "commit": "392943af99cd94cafd50a0de2e7fca24bbf65494",
        "sha256": "6f7f08c64cd2efe02a5d0c247229813c90db345d9dd6e3a451b5d24146d0f8fa",
        "file": "benchmark.json",
    },
    "pubmedqa_labeled": {
        # Official PubMedQA expert-labeled set (1,000) with abstracts (CONTEXTS).
        "url": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/"
               "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data/ori_pqal.json",
        "repo": "https://github.com/pubmedqa/pubmedqa",
        "commit": "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997",
        "sha256": "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d",
        "file": "ori_pqal.json",
    },
    "medqa_dev": {
        # MedQA-USMLE 4-option, dev split (1,272). One JSON object per line:
        # id, sent1 (question), sent2 (empty), ending0-3 (options), label (0-3).
        "url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options-hf",
        "hf_id": "GBaker/MedQA-USMLE-4-options-hf",
        "file": "dev.json",
        "expected_n": 1272,
    },
    "cupcase": {
        # CUPCase (Perets et al., AAAI 2025), 3,562 case reports, test split.
        # Column names from the authors' eval config:
        # github.com/nadavlab/CUPCase lm_eval_evaluation/lm_eval/tasks/cupcase/cupcase_qa.yaml
        "url": "https://huggingface.co/datasets/ofir408/CupCase",
        "hf_id": "ofir408/CupCase",
        "split": "test",
    },
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssl_contexts():
    # Try the system certificates first (works behind university/corporate
    # proxies). python.org macOS installers ship without root certificates,
    # so fall back to certifi's bundle if it is installed.
    import ssl
    yield "system", ssl.create_default_context()
    try:
        import certifi
        yield "certifi", ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass


def _download(url, path):
    tmp = path + ".part"
    last = None
    for name, ctx in _ssl_contexts():
        try:
            with urllib.request.urlopen(url, context=ctx, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, path)   # only a complete download gets the real name
            return
        except urllib.error.URLError as e:
            last = e
            if os.path.exists(tmp):
                os.remove(tmp)
            if "CERTIFICATE_VERIFY_FAILED" not in str(e):
                raise
            print(f"  SSL check failed with {name} certificates, trying next option")
    raise SystemExit(
        f"SSL certificate check failed for {url}\nFix with ONE of:\n"
        "  pip install certifi            (then re-run)\n"
        '  open "/Applications/Python 3.13/Install Certificates.command"') from last


def fetch(src, raw_dir):
    path = os.path.join(raw_dir, src["file"])
    if not os.path.exists(path):
        print(f"Downloading {src['url']}")
        _download(src["url"], path)
    got = sha256_of(path)
    if got != src["sha256"]:
        raise SystemExit(f"Checksum mismatch for {path}\n expected {src['sha256']}\n got      {got}\n"
                         "Delete the file and re-run; if it persists the pinned file changed.")
    print(f"OK  {src['file']}  sha256 verified")
    return path


def record(dataset, qid, q, options, answer, context=None, meta=None):
    assert answer in options, (dataset, qid)
    assert all(str(v).strip() for v in options.values()), (dataset, qid)
    return {"id": qid, "dataset": dataset, "question": q.strip(),
            "options": options, "answer": answer, "answer_text": options[answer],
            "context": context, "meta": meta or {}}


def sample(keys, n=N, seed=SEED):
    return sorted(random.Random(seed).sample(sorted(keys), n))


def write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dist = {}
    for r in rows:
        dist[r["answer"]] = dist.get(r["answer"], 0) + 1
    dist = dict(sorted(dist.items()))
    print(f"Wrote {len(rows)} -> {path}  answer dist {dist}")
    return {"file": os.path.basename(path), "n": len(rows), "answer_dist": dist,
            "sha256": sha256_of(path)}


def build_mirage_sets(mirage, pqal, out):
    info = {}
    for name in ["medmcqa"]:
        d = mirage[name]
        rows = [record(name, k, d[k]["question"], d[k]["options"], d[k]["answer"])
                for k in sample(d.keys())]
        info[name] = {"pool_size": len(d), **write(rows, f"{out}/{name}_300.jsonl")}

    d = mirage["pubmedqa"]
    rows = []
    for k in sample(d.keys()):
        src = pqal[k]
        assert src["final_decision"] == d[k]["options"][d[k]["answer"]], k
        rows.append(record("pubmedqa", k, d[k]["question"], d[k]["options"], d[k]["answer"],
                           context=src["CONTEXTS"],
                           meta={"context_labels": src["LABELS"], "mesh_terms": src["MESHES"],
                                 "year": src.get("YEAR"),
                                 # abstract conclusion: leaks the answer, keep out of prompts
                                 "long_answer": src["LONG_ANSWER"]}))
    info["pubmedqa"] = {"pool_size": len(d), **write(rows, f"{out}/pubmedqa_300.jsonl")}
    return info


def _hf_tools():
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("MedQA and CUPCase need: pip install datasets huggingface_hub")
    return load_dataset, HfApi, hf_hub_download


def build_medqa_dev(out, raw_dir, revision=None):
    _, HfApi, hf_hub_download = _hf_tools()
    src = SOURCES["medqa_dev"]
    sha = HfApi().dataset_info(src["hf_id"], revision=revision).sha
    print(f"MedQA dev: {src['url']} @ {sha}")
    path = hf_hub_download(src["hf_id"], src["file"], repo_type="dataset",
                           revision=sha, local_dir=os.path.join(raw_dir, "medqa_hf"))
    text = open(path, encoding="utf-8").read().strip()
    items = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    if len(items) != src["expected_n"]:
        raise SystemExit(f"MedQA dev: expected {src['expected_n']} questions, found {len(items)}")
    pool = {}
    for it in items:
        q = (it["sent1"] + " " + (it.get("sent2") or "")).strip()
        opts = {"ABCD"[k]: str(it[f"ending{k}"]).strip() for k in range(4)}
        assert len({v.lower() for v in opts.values()}) == 4, it["id"]
        pool[it["id"]] = (q, opts, "ABCD"[int(it["label"])])
    rows = [record("medqa", k, *pool[k]) for k in sample(pool.keys())]
    print("MedQA example:", rows[0]["question"][:200], rows[0]["options"], rows[0]["answer"])
    return {"pool_size": len(pool), "split": "dev", "hf_revision": sha,
            "raw_sha256": sha256_of(path), **write(rows, f"{out}/medqa_300.jsonl")}


def build_cupcase(out, revision=None):
    load_dataset, HfApi, _ = _hf_tools()
    src = SOURCES["cupcase"]
    # Resolve the exact dataset commit so the manifest records what was used
    sha = HfApi().dataset_info(src["hf_id"], revision=revision).sha
    print(f"CUPCase: {src['url']} @ {sha}")
    ds = load_dataset(src["hf_id"], split=src["split"], revision=sha)

    cols = ["clean_case_presentation", "correct_diagnosis",
            "distractor1", "distractor2", "distractor3"]
    missing = set(cols) - set(ds.column_names)
    if missing:
        raise SystemExit(f"CUPCase columns missing: {missing}. Available: {ds.column_names}")

    def ok(r):
        opts = [r[c] for c in cols[1:]]
        if not (r["clean_case_presentation"] or "").strip():
            return False
        if any(not (o or "").strip() for o in opts):
            return False
        return len({o.strip().lower() for o in opts}) == 4   # unchanged, so the same 300 cases are drawn

    valid = [i for i in range(len(ds)) if ok(ds[i])]
    print(f"CUPCase: {len(ds)} cases, {len(valid)} usable")

    rows = []
    for i in sample(valid):
        r = ds[i]
        # Strip trailing periods: in CUPCase every correct diagnosis ends with "."
        # and no ICD-10 distractor does, so the period alone would give the answer away.
        opts = [r[c].strip().rstrip(".").strip() for c in cols[1:]]   # index 0 = correct diagnosis
        order = list(range(4))
        random.Random(SEED * 100003 + i).shuffle(order)
        options = {"ABCD"[k]: opts[j] for k, j in enumerate(order)}
        rows.append(record("cupcase", str(r.get("case_id", r.get("id", i))),
                           r["clean_case_presentation"], options, "ABCD"[order.index(0)],
                           meta={"hf_row_index": i}))
    return {"pool_size": len(ds), "usable": len(valid), "hf_revision": sha,
            "note": "Trailing periods stripped from all options: every correct diagnosis "
                    "ended with '.' and no ICD-10 distractor did, which leaked the answer.",
            **write(rows, f"{out}/cupcase_300.jsonl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="subsets")
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--skip-cupcase", action="store_true")
    ap.add_argument("--medqa-revision", default=None,
                    help="HF commit sha to pin MedQA (default: latest; recorded in manifest)")
    ap.add_argument("--cupcase-revision", default=None,
                    help="HF commit sha to pin CUPCase (default: latest; recorded in manifest)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.raw, exist_ok=True)

    mirage = json.load(open(fetch(SOURCES["mirage"], a.raw)))
    pqal = json.load(open(fetch(SOURCES["pubmedqa_labeled"], a.raw)))
    datasets_info = {"medqa": build_medqa_dev(a.out, a.raw, a.medqa_revision)}
    datasets_info.update(build_mirage_sets(mirage, pqal, a.out))
    if not a.skip_cupcase:
        datasets_info["cupcase"] = build_cupcase(a.out, a.cupcase_revision)

    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": SEED, "n_per_dataset": N, "sources": SOURCES,
                "datasets": datasets_info, "python": sys.version.split()[0]}
    with open(f"{a.out}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest -> {a.out}/manifest.json")


if __name__ == "__main__":
    main()
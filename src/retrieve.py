"""Step 4: retrieval over the MedRAG textbook snippets.

4a  Two retrievers: BM25 (bm25s, a fast BM25Okapi) and a dense retriever
    (sentence-transformers all-MiniLM-L6-v2 by default, MedCPT optional).
4b  Recall@k with string matching (the datasets have no passage labels).

Everything slow is cached under corpus/ (indexes, embeddings) and
outputs/step4/retrieval/ (top-k passages per question), so it runs once.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CORPUS_DIR = Path("corpus")
RETRIEVAL_DIR = Path("outputs") / "step4" / "retrieval"

DENSE_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "medcpt": ("ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"),
}


# ---------------------------------------------------------------- corpus
def load_corpus(corpus_dir=CORPUS_DIR):
    """MedRAG/textbooks as a DataFrame with id, title, contents (125,847 rows).
    Downloaded once from Hugging Face, then read from corpus/textbooks.parquet."""
    corpus_dir = Path(corpus_dir)
    path = corpus_dir / "textbooks.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from datasets import load_dataset
    ds = load_dataset("MedRAG/textbooks", split="train")
    df = ds.to_pandas()
    if "contents" not in df.columns:            # contents = title + content in MedRAG
        df["contents"] = df["title"].fillna("") + ". " + df["content"].fillna("")
    df = df[["id", "title", "contents"]].reset_index(drop=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def make_query(rec):
    """Query = question text + the answer options (same for both retrievers)."""
    opts = " ".join(f"{k}. {v}" for k, v in rec["options"].items())
    return f"{rec['question']}\n{opts}"


# ---------------------------------------------------------------- BM25
class BM25Retriever:
    name = "bm25"

    def __init__(self, texts, index_dir=CORPUS_DIR / "bm25s_index"):
        import bm25s
        self._bm25s = bm25s
        index_dir = Path(index_dir)
        if (index_dir / "params.index.json").exists():
            self.model = bm25s.BM25.load(str(index_dir))
            print(f"BM25 index loaded from {index_dir}")
        else:
            print(f"Building BM25 index over {len(texts):,} snippets ...")
            tokens = bm25s.tokenize(list(texts), lower=True, stopwords="en", show_progress=False)
            self.model = bm25s.BM25()          # BM25Okapi defaults: k1=1.5, b=0.75
            self.model.index(tokens, show_progress=False)
            index_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(index_dir))
            print(f"BM25 index saved to {index_dir}")

    def search(self, queries, k=10):
        q = self._bm25s.tokenize(list(queries), lower=True, stopwords="en", show_progress=False)
        idx, scores = self.model.retrieve(q, k=k, show_progress=False)
        return np.asarray(idx), np.asarray(scores, dtype=float)


# ---------------------------------------------------------------- dense
class DenseRetriever:
    """Cosine similarity between query and snippet embeddings.
    minilm: one sentence-transformers model for both sides (vectors normalised).
    medcpt: separate query / article encoders, [CLS] vectors, dot product (as in MedCPT)."""

    def __init__(self, texts, kind="minilm", titles=None, corpus_dir=CORPUS_DIR,
                 batch_size=256, device=None):
        import torch
        self.kind = kind
        self.name = f"dense_{kind}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        emb_path = Path(corpus_dir) / f"emb_{kind}.npy"
        self._load_query_encoder()
        if emb_path.exists():
            self.emb = np.load(emb_path)
            print(f"Embeddings loaded from {emb_path}: {self.emb.shape}")
        else:
            if self.device == "cpu":
                print("No GPU: encoding 126K snippets on CPU can take an hour or more.")
            self.emb = self._encode_corpus(list(texts), titles, batch_size)
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(emb_path, self.emb)
            print(f"Embeddings saved to {emb_path}: {self.emb.shape}")

    def _load_query_encoder(self):
        if self.kind == "minilm":
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer(DENSE_MODELS["minilm"], device=self.device)
        else:
            from transformers import AutoModel, AutoTokenizer
            qname, _ = DENSE_MODELS["medcpt"]
            self.q_tok = AutoTokenizer.from_pretrained(qname)
            self.q_enc = AutoModel.from_pretrained(qname).to(self.device).eval()

    def _encode_corpus(self, texts, titles, batch_size):
        print(f"Encoding {len(texts):,} snippets with {self.kind} on {self.device} ...")
        if self.kind == "minilm":
            e = self.st.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=True)
            return e.astype(np.float16)
        import torch
        from transformers import AutoModel, AutoTokenizer
        _, aname = DENSE_MODELS["medcpt"]
        tok = AutoTokenizer.from_pretrained(aname)
        enc = AutoModel.from_pretrained(aname).to(self.device).eval()
        if self.device == "cuda":
            enc = enc.half()
        titles = titles if titles is not None else [""] * len(texts)
        out = []
        bs = min(batch_size, 64)
        for i in range(0, len(texts), bs):
            pairs = [[t or "", x] for t, x in zip(titles[i:i + bs], texts[i:i + bs])]
            with torch.no_grad():
                b = tok(pairs, truncation=True, padding=True, max_length=512,
                        return_tensors="pt").to(self.device)
                out.append(enc(**b).last_hidden_state[:, 0, :].float().cpu().numpy())
            if (i // bs) % 200 == 0:
                print(f"  {i:,}/{len(texts):,}")
        del enc
        return np.concatenate(out).astype(np.float16)

    def _encode_queries(self, queries):
        if self.kind == "minilm":
            return self.st.encode(list(queries), batch_size=64, normalize_embeddings=True,
                                  convert_to_numpy=True)
        import torch
        out = []
        for i in range(0, len(queries), 32):
            with torch.no_grad():
                b = self.q_tok(list(queries[i:i + 32]), truncation=True, padding=True,
                               max_length=512, return_tensors="pt").to(self.device)
                out.append(self.q_enc(**b).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(out)

    def search(self, queries, k=10):
        import torch
        q = torch.tensor(self._encode_queries(queries), dtype=torch.float32, device=self.device)
        E = torch.from_numpy(self.emb)
        # score the corpus in blocks to keep memory small
        block = 32768
        best_s = torch.full((len(q), k), -1e9, device=self.device)
        best_i = torch.zeros((len(q), k), dtype=torch.long, device=self.device)
        for start in range(0, E.shape[0], block):
            e = E[start:start + block].to(self.device, dtype=torch.float32)
            s = q @ e.T
            s_k, i_k = s.topk(min(k, s.shape[1]), dim=1)
            cat_s = torch.cat([best_s, s_k], dim=1)
            cat_i = torch.cat([best_i, i_k + start], dim=1)
            best_s, pos = cat_s.topk(k, dim=1)
            best_i = cat_i.gather(1, pos)
        return best_i.cpu().numpy(), best_s.cpu().numpy().astype(float)


# ---------------------------------------------------------------- retrieve + cache
def retrieval_path(dataset, retriever_name, out_dir=RETRIEVAL_DIR):
    return Path(out_dir) / f"{dataset}__{retriever_name}.jsonl"


def retrieve_all(records, retriever, corpus, k=10, out_dir=RETRIEVAL_DIR):
    """Top-k passages for every record, saved once per (dataset, retriever).
    Returns {question id (str): [{"doc_id", "title", "text", "score"}, ...]}."""
    dataset = records[0]["dataset"]
    path = retrieval_path(dataset, retriever.name, out_dir)
    if path.exists():
        rows = [json.loads(l) for l in open(path)]
        if len(rows) == len(records) and len(rows[0]["hits"]) >= k:
            return {r["id"]: r["hits"][:k] for r in rows}
    idx, scores = retriever.search([make_query(r) for r in records], k=k)
    ids, titles, texts = corpus["id"].values, corpus["title"].values, corpus["contents"].values
    out = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec, ii, ss in zip(records, idx, scores):
            hits = [{"doc_id": str(ids[i]), "title": str(titles[i]), "text": str(texts[i]),
                     "score": float(s)} for i, s in zip(ii, ss)]
            out[str(rec["id"])] = hits
            f.write(json.dumps({"id": str(rec["id"]), "dataset": dataset, "hits": hits}) + "\n")
    print(f"{dataset} / {retriever.name}: top-{k} saved to {path}")
    return out


def load_hits(dataset, retriever_name, k=5, out_dir=RETRIEVAL_DIR):
    path = retrieval_path(dataset, retriever_name, out_dir)
    return {json.loads(l)["id"]: json.loads(l)["hits"][:k] for l in open(path)}


# ---------------------------------------------------------------- matching (4b, 4d)
STOPWORDS = set("""a an the of and or in on at to for with by from as is are was were be been being
into onto than that this these those its it not no nor due per via other others type""".split())

# CUPCase diagnoses are long, so they use the content-word rule; everything else exact match
MATCH_RULE = {"cupcase": "content"}


def _tokens(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def content_words(s):
    return {w for w in _tokens(s) if w not in STOPWORDS and len(w) > 1}


def mentions(answer, passage, rule="exact"):
    """exact:   the answer appears in the passage (case-insensitive, punctuation ignored,
                whole words only).
    content: at least half of the answer's content words appear in the passage."""
    if rule == "content":
        cw = content_words(answer)
        if cw:
            return len(cw & set(_tokens(passage))) / len(cw) >= 0.5
    a = " ".join(_tokens(answer))
    return bool(a) and f" {a} " in f" {' '.join(_tokens(passage))} "


def recall_at_k(records, hits, k=5, rule=None):
    """Share of questions with the gold answer in any top-k passage. Also reports how often
    a top-k passage mentions a *wrong* option (the mean over distractors), as a baseline:
    the query contains every option, so passages can match distractors too."""
    gold_hits, dis_hits = [], []
    for rec in records:
        ds = rec["dataset"]
        r = rule or MATCH_RULE.get(ds, "exact")
        ps = [h["text"] for h in hits[str(rec["id"])][:k]]
        gold = rec["options"][rec["answer"]]
        gold_hits.append(any(mentions(gold, p, r) for p in ps))
        wrong = [v for key, v in rec["options"].items() if key != rec["answer"]]
        dis_hits.append(np.mean([any(mentions(w, p, r) for p in ps) for w in wrong]))
    return float(np.mean(gold_hits)), float(np.mean(dis_hits))


# ---------------------------------------------------------------- prompt with evidence (4c)
RAG_HEADER = "Here are passages from medical textbooks. Use them if they help."


def evidence_block(hits, k=5, max_chars=1200):
    parts = []
    for i, h in enumerate(hits[:k], 1):
        text = h["text"] if len(h["text"]) <= max_chars else h["text"][:max_chars] + " ..."
        parts.append(f"Passage {i}: {text}")
    return RAG_HEADER + "\n\n" + "\n\n".join(parts) + "\n\n"


def make_rag_builder(build_prompt, hits_by_dataset, k=5, max_chars=1200):
    """Wrap data.build_prompt so the top-k passages come before the usual prompt."""
    def build(rec, method, *args, **kwargs):
        hits = hits_by_dataset[rec["dataset"]][str(rec["id"])]
        return evidence_block(hits, k, max_chars) + build_prompt(rec, method, *args, **kwargs)
    return build

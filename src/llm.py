"""Call the model, with retries and a cache on disk.

Every reply is appended to outputs/<step>/<dataset>__<method>__<retrieval>__<model>.jsonl
the moment it arrives. Before calling, we skip any question already in that file,
so a crashed or stopped run continues where it left off, and no call is paid twice.

Providers:
    "openai" / "anthropic"  API models; keys from OPENAI_API_KEY or ANTHROPIC_API_KEY
                            (on Colab: the Secrets panel, key icon).
    "hf"                    an open model run on the Colab GPU with transformers,
                            e.g. MODEL = "Qwen/Qwen2.5-7B-Instruct" (as in the paper).
    "mock"                  free fake model with random answers, to test the pipeline.

Each saved row holds: dataset, question id, method, retrieval setting, model,
raw reply text and the parsed fields (implementation plan, Setup).
"""
import json
import random
import zlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from . import config, parse

_lock = threading.Lock()
_clients = {}


# ---------------------------------------------------------------------------
# One call to one provider
# ---------------------------------------------------------------------------
def _ask_openai(prompt, model):
    if "openai" not in _clients:
        from openai import OpenAI
        _clients["openai"] = OpenAI()
    params = dict(model=model, messages=[{"role": "user", "content": prompt}],
                  max_completion_tokens=config.MAX_TOKENS, temperature=config.TEMPERATURE)
    try:
        r = _clients["openai"].chat.completions.create(**params)
    except Exception as e:   # some newer models only accept the default temperature
        if "temperature" not in str(e):
            raise
        params.pop("temperature")
        r = _clients["openai"].chat.completions.create(**params)
    u = r.usage
    return r.choices[0].message.content or "", {"in": u.prompt_tokens, "out": u.completion_tokens}


def _ask_anthropic(prompt, model):
    if "anthropic" not in _clients:
        import anthropic
        _clients["anthropic"] = anthropic.Anthropic()
    r = _clients["anthropic"].messages.create(
        model=model, max_tokens=config.MAX_TOKENS, temperature=config.TEMPERATURE,
        messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, {"in": r.usage.input_tokens, "out": r.usage.output_tokens}


def _ask_hf(prompt, model):
    """Open model on the local GPU. Loaded once; greedy decoding = temperature 0."""
    if ("hf", model) not in _clients:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kwargs = {"device_map": "auto"}
        if config.HF_LOAD_4BIT:      # fits a 7B model on a 16 GB T4
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                               bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        tok = AutoTokenizer.from_pretrained(model)
        _clients[("hf", model)] = (tok, AutoModelForCausalLM.from_pretrained(model, **kwargs))
    tok, lm = _clients[("hf", model)]
    import torch
    # return_dict=True: works with old and new transformers (newer versions return a dict anyway)
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    enc = {k: v.to(lm.device) for k, v in enc.items()}
    n_in = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = lm.generate(**enc, max_new_tokens=config.MAX_TOKENS, do_sample=False,
                          temperature=None, top_p=None, top_k=None,   # silence sampling warnings
                          pad_token_id=tok.eos_token_id)
    new = out[0, n_in:]
    return tok.decode(new, skip_special_tokens=True), {"in": int(n_in), "out": int(len(new))}


def _ask_mock(prompt, model):
    """Free fake model for testing the pipeline. Its answers are random."""
    rng = random.Random(zlib.crc32(prompt.encode()))
    letters = "ABC" if "C. maybe" in prompt else "ABCD"
    if rng.random() < 0.8:            # mostly JSON, as the prompts ask
        reply = {"answer": rng.choice(letters), "confidence": rng.choice([60, 75, 85, 90, 95])}
        if "Symptoms and signs:" in prompt:
            reply = {"atypicality": [rng.choice([0.25, 0.5, 0.75, 1]) for _ in range(rng.randint(1, 4))],
                     **reply, "difficulty": rng.randint(3, 8)}
        elif "Situation Atypicality" in prompt:
            reply = {"atypicality": [rng.choice([0.2, 0.5, 0.8])], **reply, "difficulty": rng.randint(3, 8)}
        return json.dumps(reply), {"in": len(prompt) // 4, "out": 30}
    lines = []                        # sometimes the paper's text format, to test the fallback
    if "Symptoms and signs:" in prompt:
        lines += ["Symptoms and signs:"] + [f"- Symptom {i}: {rng.choice([0.25, 0.5, 0.75, 1])}"
                                            for i in range(1, rng.randint(2, 5))]
    elif "Situation Atypicality" in prompt:
        lines.append(f"Situation Atypicality: {rng.choice([0.2, 0.5, 0.8])}")
    lines += ["Response:", f"- Answer (letter): {rng.choice(letters)}",
              f"- Difficulty: {rng.randint(3, 8)}", f"- Confidence: {rng.choice([60, 75, 85, 90, 95])}%"]
    return "\n".join(lines), {"in": len(prompt) // 4, "out": 60}


def ask(prompt, provider=None, model=None, retries=6):
    """Send one prompt; return (reply_text, token_usage). Retries on errors."""
    provider = provider or config.PROVIDER
    model = model or config.MODEL
    fn = {"openai": _ask_openai, "anthropic": _ask_anthropic, "hf": _ask_hf, "mock": _ask_mock}[provider]
    for attempt in range(retries):
        try:
            return fn(prompt, model)
        except (AttributeError, TypeError, KeyError, NameError, ImportError):
            raise                       # a bug in the code: retrying will not help
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = min(60, 2 ** attempt) + random.random()
            print(f"  error ({type(e).__name__}: {str(e)[:120]}), retrying in {wait:.0f}s")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Many calls, cached
# ---------------------------------------------------------------------------
def output_path(step, dataset, method, retrieval="noret", model=None):
    model = (model or config.MODEL).replace("/", "_")
    folder = config.OUTPUTS_DIR / step
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{dataset}__{method}__{retrieval}__{model}__{config.PROMPT_VERSION}.jsonl"


def load_outputs(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(records, method, build_prompt, step="step2", retrieval="noret",
        provider=None, model=None, workers=8, limit=None):
    """Ask the model every question in `records` (skipping cached ones).

    build_prompt(rec, method) -> prompt text. Returns the path of the output file.
    """
    provider = provider or config.PROVIDER
    model = model or config.MODEL
    dataset = records[0]["dataset"]
    path = output_path(step, dataset, method, retrieval, model)
    done = {row["id"] for row in load_outputs(path)}
    todo = [r for r in records[:limit] if r["id"] not in done]
    print(f"{dataset} / {method} / {retrieval}: {len(done)} cached, {len(todo)} to run -> {path.name}")

    def one(rec):
        prompt = build_prompt(rec, method)
        text, usage = ask(prompt, provider, model)
        row = {"id": rec["id"], "dataset": dataset, "method": method, "retrieval": retrieval,
               "provider": provider, "model": model, "gold": rec["answer"],
               "prompt": prompt, "response": text,
               "parsed": parse.parse_reply(text, method, len(rec["options"])),
               "usage": usage, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if provider == "hf":
        workers = 1                   # one GPU model: one question at a time
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, rec) for rec in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:
                failed += 1
                print(f"  gave up on one question: {type(e).__name__}: {str(e)[:150]}")
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} done")
    if failed:
        print(f"  {failed} questions failed; run the same cell again to retry only those.")
    return path

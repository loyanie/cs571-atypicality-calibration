"""Load the 300-question subsets and turn each record into prompt text."""
import json

from . import config


def load_subset(name):
    """Return the list of question records for one dataset (e.g. "medqa")."""
    path = config.DATA_DIR / f"{name}_300.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def format_options(options):
    return "\n".join(f"{letter}. {text}" for letter, text in options.items())


def format_question(rec):
    """The text that replaces {question} in a prompt template."""
    if rec["dataset"] == "pubmedqa":
        # PubMedQA is answered from its abstract. The abstract's conclusion
        # (meta["long_answer"]) gives the answer away, so it is never shown.
        context = "\n".join(rec["context"])
        return (f"Context: {context}\n\nQuestion: {rec['question']}\n\n"
                f"Options:\n{format_options(rec['options'])}")
    if rec["dataset"] == "cupcase":
        return (f"Case presentation: {rec['question']}\n\n"
                f"Question: What is the most likely final diagnosis?\n\n"
                f"Options:\n{format_options(rec['options'])}")
    return f"{rec['question']}\n\nOptions:\n{format_options(rec['options'])}"


def load_template(method):
    return (config.PROMPTS_DIR / f"{method}.txt").read_text(encoding="utf-8")


def build_prompt(rec, method):
    # .replace instead of .format: question text may contain { } characters
    return load_template(method).replace("{question}", format_question(rec))

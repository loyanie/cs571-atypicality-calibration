"""Project settings shared by every notebook.

Change MODEL settings here (or override them at the top of a notebook).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Where the project lives.
# On Colab the Drive folder is usually /content/drive/MyDrive/CS571_project.
# Set the environment variable PROJECT_DIR to override.
# ---------------------------------------------------------------------------
_CANDIDATES = [
    os.environ.get("PROJECT_DIR", ""),
    "/content/drive/MyDrive/CS571_project",
    str(Path(__file__).resolve().parent.parent),   # the folder that holds src/
]
PROJECT_DIR = next(Path(p) for p in _CANDIDATES if p and Path(p, "src").is_dir())

DATA_DIR = PROJECT_DIR / "Data" / "subsets"     # output of build_all_subsets.py
PROMPTS_DIR = PROJECT_DIR / "prompts"
OUTPUTS_DIR = PROJECT_DIR / "outputs"           # raw model replies, never deleted
RESULTS_DIR = PROJECT_DIR / "results"           # tables and figures

DATASETS = ["medqa", "medmcqa", "pubmedqa", "cupcase"]
METHODS = ["vanilla", "atypical_scenario", "atypical_presentations"]

SEED = 42

# Prompt version: part of every output file name, so replies to different prompt
# versions are never mixed or reused from the cache.
#   v1: JSON line with example numbers (Qwen copied them; results invalid)
#   v2: JSON line with placeholders such as <0-100>
PROMPT_VERSION = "v2"
TEMPERATURE = 0.0
MAX_TOKENS = 800          # enough for a list of symptom scores + the answer block

# ---------------------------------------------------------------------------
# Model (proposal: "a low-cost API model and an open model (Qwen2.5-7B)").
# PROVIDER: "openai" or "anthropic" for the API model, "hf" for Qwen on a Colab GPU,
#           "mock" for a free fake model when testing.
# MODEL:    the exact model name, e.g. "gpt-4o-mini" or "Qwen/Qwen2.5-7B-Instruct".
# Keep the same model for every step, so results stay comparable.
# ---------------------------------------------------------------------------
PROVIDER = "openai"
MODEL = "gpt-4o-mini"
HF_LOAD_4BIT = False      # True to fit Qwen2.5-7B on a 16 GB T4 GPU (needs bitsandbytes)

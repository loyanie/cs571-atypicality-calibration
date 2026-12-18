# Retrieval-Augmented and Atypicality-Aware Confidence Calibration for Medical LLMs

CS571 final project, Emory University (Fall 2026)
**Loyani Loyani** and **Yuhe Gao**

When a medical language model says it is 80% sure, is it right 80% of the time? This project tests
*Atypical Presentations Recalibration* ([Qin et al., 2024](https://aclanthology.org/2024.findings-emnlp.142/)),
which lowers a model's confidence when it judges a patient case to be atypical. We ask two questions:

- **RQ1:** Does the method still work on truly uncommon patients (real case reports from CUPCase), not only on exam questions?
- **RQ2:** Do retrieved textbook passages, and evidence signals built from them, make confidence more reliable?

## Main findings

| | Result |
|---|---|
| **Reproduction** | On MedQA, MedMCQA and PubMedQA, Atypical Presentations lowered calibration error (ECE) in 9 of 9 model–dataset pairs (Qwen2.5-7B on MedQA: 0.352 → 0.099). Our Qwen2.5-7B matches the paper's MedQA accuracy (0.507 vs 0.510). |
| **RQ1: uncommon cases** | On CUPCase, every model was already accurate (0.84–0.91) and well calibrated (ECE 0.024–0.087), and both atypicality methods made calibration **worse** for every model (up to 0.457). The models recognise the cases as unusual but still answer about 90% of them correctly: *unusual is not the same as uncertain*. |
| **RQ2: retrieval** | Retrieval changed accuracy significantly in 1 of 27 paired tests and ECE in 4 of 27, close to chance. On exam questions the retriever rarely finds the answer (19% of overconfident errors); on CUPCase it finds it, but the same passages also mention the wrong options. |
| **Practical value** | With plain confidence, a 0.8 threshold keeps almost every answer. After recalibration it keeps fewer, more accurate answers (GPT-4.1 mini, MedQA: 42% kept at accuracy 0.89 vs 0.79 overall). |

Models: **Qwen2.5-7B-Instruct** (4-bit, Colab T4 GPU), **GPT-4.1 mini** and **GPT-4o mini** (OpenAI API).
Datasets: 300 questions each (seed 42) from MedQA, MedMCQA, PubMedQA and CUPCase.
Retrieval corpus: MedRAG textbooks (125,847 snippets), BM25 and a dense MiniLM retriever.

## Repository layout

```
├── src/                       Project code, shared by all notebooks
│   ├── config.py              Paths, datasets, methods, seed, model settings
│   ├── data.py                Load the 300-question subsets, build prompt text
│   ├── llm.py                 Model calls (OpenAI API or Qwen on GPU) with an on-disk cache
│   ├── parse.py               Read answer, confidence and atypicality scores from replies
│   ├── calibrate.py           Atypicality recalibration: C × mean(e^(A−1))
│   ├── metrics.py             Accuracy, ECE, Brier score, AUROC, bootstrap intervals
│   ├── analysis.py            Turn saved replies into results tables
│   ├── retrieve.py            BM25 and dense retrieval, Recall@k with a chance baseline
│   ├── evidence.py            Evidence signals R and S and their variants
│   ├── demo.py, demo_app.py   Live demo (notebook and Gradio web app)
|   |--─ additional_analyses.py           Retrieval diagnostic and selective-answering analysis
├── prompts/                   Prompt templates (from Appendix B of Qin et al.)
├── Data/subsets/              The 300-question samples used in every experiment
├── notebooks/
│   ├── 02_reproduce_qin_Qwen.ipynb          Step 2: reproduction, Qwen2.5-7B
│   ├── 02_reproduce_qin_gpt-4.1-mini.ipynb  Step 2: reproduction, GPT-4.1 mini
│   ├── 02_reproduce_qin_gpt-4o-mini.ipynb   Step 2: reproduction, GPT-4o mini
│   ├── 03_cupcase.ipynb                     Step 3: uncommon cases (RQ1)
│   ├── 04_retrieval_fixed.ipynb             Step 4: retrieval and evidence signals (RQ2)
│   ├── 05_final_results.ipynb               Step 5: all tables and figures in the report
│   └── 06_live_demo.ipynb                   Live demo for the presentation

└── results/                   Final tables (CSV) and figures (PNG)
```

Not included because of size: the textbook corpus and its indexes (`corpus/`, downloaded and
built by `src/retrieve.py`) and the raw model replies (`outputs/`, one file of 300 replies per model, dataset, method and setting).

## How to run

The notebooks were written for **Google Colab** with the project folder in Google Drive.

1. Copy this repository to `MyDrive/CS571_project` in your Google Drive
   (or set the environment variable `PROJECT_DIR` to wherever it lives).
2. Open a notebook in Colab. Each notebook mounts Drive and installs what it needs in its first cell.
3. **OpenAI models:** add your key in Colab's **Secrets** panel (key icon on the left) as
   `OPENAI_API_KEY`, and switch on *Notebook access*. Never paste the key into a notebook.
4. **Qwen2.5-7B:** choose a **T4 GPU** runtime (*Runtime → Change runtime type*).
   The model is loaded in 4-bit to fit in 16 GB.
5. Run the notebooks in order (02 → 05). Every reply is saved as it arrives, so an interrupted
   run resumes where it stopped instead of repeating calls.

`05_final_results.ipynb` and `prof_analyses.py` only read saved replies and make no model calls.
To rerun the extra analysis from the project folder:

```bash
python additional_analyses.py     # writes results/comment3_retrieval_diagnostic.csv and comment4_selective_prediction.csv
```

Settings shared by all steps (in `src/config.py`): temperature 0, at most 800 output tokens,
prompt version `v2` (JSON reply with placeholders), seed 42.

## Method in one paragraph

Each question is answered once per method. **Vanilla**: the model gives an answer and a confidence *C*.
**Atypical Scenario**: it also scores how typical the whole case is, *A* ∈ [0, 1] (0 = highly atypical).
**Atypical Presentations**: it scores each symptom separately, *A₁ … A_K*. The final confidence is
*C* × mean(e^(A_k − 1)), so a fully atypical case keeps 37% of its confidence. With retrieval, the top 5
textbook passages are placed before the prompt. The evidence signals add *R* (retrieval strength) and
*S* (share of passages that mention the chosen answer) to the list of scores before averaging.

## Data sources

- MedQA: Jin et al., 2021 · MedMCQA: Pal et al., 2022 · PubMedQA: Jin et al., 2019
- CUPCase: Perets et al., 2025 (trailing periods removed from the answer options, which leaked the correct answer)
- MedRAG textbook corpus: Xiong et al., 2024

Please follow each dataset's own license and terms of use.

## Reference

The method we reproduce and extend:

> Jeremy Qin, Bang Liu, and Quoc Dinh Nguyen. 2024. *Enhancing Healthcare LLM Trust with Atypical
> Presentations Recalibration.* Findings of EMNLP 2024.

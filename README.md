# SentimentScope: transformers from scratch, then BERT

Binary sentiment classification on IMDB movie reviews (25k train / 25k test), done two ways:

- **DemoGPT, built from scratch** (~9.5M parameters): **87.1% test accuracy**, up from 76% for the
  starter notebook. The biggest wins were switching causal attention to bidirectional, longer
  context, masked pooling, and a tuned learning-rate schedule.
- **BERT re-implemented layer by layer**, then loaded with `bert-base-uncased` weights through a
  custom weight-mapping function (splitting fused Q/K/V, slicing positional embeddings):
  **93.6%**, within 0.6 points of the Hugging Face BERT baseline.

One finding worth noting: the same BERT-size architecture trained from scratch only reached ~82%.
At 109M parameters it overfits 25k reviews, so pretraining, not architecture, is what closes the gap.

The [research report](SentimentScope_Research_Report.md) walks through all 26 changes and their
effect on accuracy, including Optuna search (~53 trials) and the manual ablations that followed.

Done as Module 1 of my M.S. in AI program. Coursework notes are at the bottom.

## What’s in this repo (GitHub)

| File | Description |
|------|-------------|
| `SentimentScope_complete.ipynb` | From-scratch DemoGPT (~9.5M params, ~87% test). Saves `demogpt_imdb.pt` locally after full retrain; includes a random-batch inference cell. |
| `SentimentScope_bert_like.ipynb` | BERT-style architecture + `bert-base-uncased` weights (~109M params, ~93.6% test). Saves `demogpt_bertlike.pt` locally during training. |
| `SentimentScope_Research_Report.md` | Full write-up: methods, results, and takeaways. |
| `hyperparameter_optimization_log.txt` | Optuna + manual experiment logs. |
| `requirements.txt` | Python dependencies. |

**Not tracked in git** (see `.gitignore`): `aclImdb/`, `*.pt`, `*.tar.gz`, `*.gz` — keeps the repo small and avoids Udacity’s **>1,000 files per zip** limit. Clone this repo, then add the dataset archive yourself (next section).

## Coursework: Udacity zip

Include **`aclImdb_v1.tar.gz`** next to the notebooks (same folder as this README). Do **not** zip the extracted `aclImdb/` tree (tens of thousands of files). Both notebooks extract the archive automatically when `aclImdb/` is missing.

## Setup

```bash
cd ms-ai-program-module-01-transformers   # or your clone root
pip install -r requirements.txt
```

Place `aclImdb_v1.tar.gz` in this directory if it is not already there.

## Running

Run Jupyter from **this directory** so paths `aclImdb/...` resolve correctly.

1. Open `SentimentScope_complete.ipynb` → **Run All** (or top to bottom). First cells unpack the dataset if needed; training creates `demogpt_imdb.pt` locally.
2. Open `SentimentScope_bert_like.ipynb` → **Run All**. Hugging Face downloads tokenizer/BERT weights on first use (internet required). Training writes `demogpt_bertlike.pt` locally.

**Hardware:** GPU strongly recommended; CPU works but is much slower.  
**Approx. runtime (reference):** ~13 min complete notebook, ~30 min BERT-like on an RTX 4080 Laptop GPU — your machine will vary.

## Coursework: rubric checklist

- **Test accuracy >75%** — Reported in both notebooks (`SentimentScope_complete.ipynb`, `SentimentScope_bert_like.ipynb`).
- **Written report + takeaways** — `SentimentScope_Research_Report.md` (summary tables, insights sections).

## Coursework: submission tag

Stable snapshot for reviewers: git tag `module-01-final-submission` on `main` (adjust if you retag after updates).

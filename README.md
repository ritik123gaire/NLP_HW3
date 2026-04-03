# NLP HW3 — Measuring Hate Speech classification

Experimental pipeline comparing **LoRA fine-tuned transformers**, **zero-shot LLMs** (local + Groq), and **TF–IDF baselines** on [`ucberkeley-dlab/measuring-hate-speech`](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech).

**Content warning:** the dataset contains offensive and hateful text.

## Setup

Python 3.10+ recommended.

```powershell
cd NLP_HW3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY` for cloud zero-shot. Keep secrets in `.env`, not in the example file.

If you want to use local zero-shot, install Ollama and pull at least one model:

```powershell
"C:\Users\default.LAPTOP-KBBOSBHD\AppData\Local\Programs\Ollama\ollama.exe" pull llama3.2
```

## Data preparation

The Hugging Face release has a single annotator-level split. The script **aggregates to one row per `comment_id`**, defines a binary label with threshold **mean(score) > 0.5** on `hate_speech_score` / `hate` / `label` (depending on config), and performs a **stratified train / validation / test split** so the same comment never appears in both train and test.

```powershell
python src/01_prepare_data.py
```

Options:

- `--max-comments N` — stratified subsample of comments (faster experiments).
- `--test-size 0.2` — test fraction (default 0.2).
- `--val-fraction-of-train 0.1` — validation fraction taken from the training pool.

Outputs: `data/processed/train_comments.csv`, `val_comments.csv`, `test_comments.csv`, `split_stats.json`.

## Fine-tuning (LoRA)

Two base encoders (not task-specific checkpoints):

- `distilbert-base-uncased`
- `roberta-base`

```powershell
python src/02_train_lora.py --model-name distilbert-base-uncased
python src/02_train_lora.py --model-name roberta-base
```

Checkpoints and tokenizer: `outputs/model_lora_<slug>/final/`.  
Test predictions: `outputs/predictions_ft_distilbert_base_uncased.csv`, `outputs/predictions_ft_roberta_base.csv`.

Adjust batch size if you run out of GPU memory (`--batch-size`). CPU training is possible but slow.

## Zero-shot LLMs

**Local (Ollama / LM Studio)** — OpenAI-compatible server, default `http://localhost:11434/v1`:

```powershell
python src/04_zeroshot_local.py --model llama3.2
```

Use `--max-rows` for a quick smoke test. Override URL/model with env vars in `.env` (`LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`). On Windows, Ollama may not be on `PATH`; you can run it with the full executable path if needed.

**Groq (API)**:

```powershell
python src/05_zeroshot_groq.py
```

Optional: `--model llama-3.1-8b-instant`, `--max-rows`, `--sleep` for rate limits.

Prompting and parsing live in `src/llm_common.py`. Unparseable outputs fall back to the **training-set majority class** (not the test distribution).

If you do not want to use Groq, you can still satisfy the assignment by evaluating two different local models through Ollama, for example `llama3.2` and `mistral`.

## Baselines

Bag-of-words **TF–IDF (1–2 grams)** + **logistic regression** (balanced class weights), plus saved **majority** and **uniform random** baselines:

```powershell
python src/06_baselines.py
```

Outputs: `outputs/predictions_bow.csv`, `predictions_baseline_majority.csv`, `predictions_baseline_random.csv`.

## Aggregate metrics

```powershell
python src/07_metrics.py
```

Writes `outputs/results_table.csv` with accuracy, macro-F1, F1 on hate (positive class), and ROC-AUC / PR-AUC when `prob_hate` is present.

## End-to-end (without zero-shot)

```powershell
python run_pipeline.py
```

Add `--max-comments 8000` for a smaller run. Zero-shot scripts are run manually (local LLM / API key).

## Outputs layout

| File pattern | Description |
|--------------|-------------|
| `predictions_ft_*.csv` | Fine-tuned model test predictions |
| `predictions_zs_local.csv` | Local LLM zero-shot |
| `predictions_zs_groq.csv` | Groq zero-shot |
| `predictions_bow.csv` | TF–IDF + logistic regression |
| `predictions_baseline_*.csv` | Majority / random |
| `results_table.csv` | Metrics for all available runs |

Each prediction file includes `comment_id`, `gold_label`, `prediction`, and `model_name` (and `prob_hate` or `raw_output` where applicable).

Generated prediction CSVs, model checkpoints, and local environment files are ignored by git so the repository stays clean after experiments.

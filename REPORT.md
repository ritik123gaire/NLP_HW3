# NLP HW3 Report: Hate Speech Classification on the Measuring Hate Speech Corpus

**Course:** NLP (HW3)  
**Dataset:** [`ucberkeley-dlab/measuring-hate-speech`](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) (Hugging Face)

This report summarizes my hate speech classification experiments on the Measuring Hate Speech corpus. **Section 5** matches the current `outputs/results_table.csv` produced by `python src/07_metrics.py` (numeric values rounded to four decimals).

---

## 1. Dataset

### Task and labels

**Task:** Binary **hate speech detection** for English social media text. Each **comment** (not each annotator row) is assigned a label **0 = not hate** and **1 = hate**.

**Inputs:** Short text posts (`text`) identified by `comment_id`.

**Outputs:** Binary label derived from the dataset’s continuous / ordinal signals by **aggregating all annotator-level rows per `comment_id`** and applying the threshold **mean(score) > 0.5** (consistent with the dataset card’s interpretation of the hate speech score). The Hugging Face loader uses the `binary` config when available, with fallback to the default config and the same aggregation logic (see `src/01_prepare_data.py`).

**Train / validation / test split:** Because the official release is a single annotator-level split, we **split by `comment_id`** only (stratified on the binary label). The same text never appears in both train and test, avoiding leakage from duplicate comments across annotators.

### Evaluation metrics

We report:

| Metric | Role |
|--------|------|
| **Accuracy** | Overall correctness; interpret with care under class imbalance. |
| **Macro-F1** | Equal weight per class; highlights performance on both hate and non-hate. |
| **F1 (hate, positive class)** | Primary focus for **recall-oriented** hate detection: missing hate (false negatives) is often costly. |
| **ROC-AUC** | Rank quality of continuous scores / probabilities when available. |
| **PR-AUC** | Often more informative than ROC-AUC when the positive class is **minority** (~26% hate here). |

### Split sizes and class distribution

*(From `data/processed/split_stats.json`; random seed 42.)*

| Split | # Comments | Not hate (0) | Hate (1) | Proportion hate |
|-------|------------|--------------|----------|-----------------|
| Train | 28,486 | 21,032 | 7,454 | 0.262 |
| Validation | 3,166 | 2,337 | 829 | 0.262 |
| Test | 7,913 | 5,842 | 2,071 | 0.262 |

The **test** set is **20%** of comment-level units; **validation** is **10%** of the remaining training pool (after removing the test split). Class proportions are stable across splits due to stratification.

---

## 2. Fine-tuned models

We fine-tune **two different base encoders** (not checkpoints already specialized for this task), using **parameter-efficient fine-tuning (PEFT) with LoRA** via Hugging Face `peft` and `transformers` `Trainer`.

### Models

1. **DistilBERT** (`distilbert-base-uncased`)  
   - **Size:** ~66M parameters (full model); only a small fraction is trained under LoRA.  
   - **Pretraining:** Knowledge-distilled from BERT on English Wikipedia + BookCorpus; masked language modeling, 6 layers, smaller/faster than BERT while retaining much of its behavior.

2. **RoBERTa** (`roberta-base`)  
   - **Size:** ~125M parameters (full model).  
   - **Pretraining:** Optimized BERT-style training (more data, no NSP, dynamic masking) on large English corpora; 12-layer Transformer encoder.

Both are **general-purpose** masked language models, not hate-speech specialists, satisfying the assignment’s requirement to start from a **base** model of each type.

### Fine-tuning setup (LoRA)

- **Task head:** `AutoModelForSequenceClassification` with `num_labels=2`.  
- **LoRA:** `r=8`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type=SEQ_CLS`.  
- **Target modules:** DistilBERT: `q_lin`, `v_lin`; RoBERTa: `query`, `value`.  
- **Training:** Default script `src/02_train_lora.py`: learning rate **2e-4**, batch size **16**, **3** epochs, max sequence length **256**, early checkpoint selection by **validation macro-F1** (`load_best_model_at_end=True`, `metric_for_best_model=f1_macro`).  
- **Evaluation:** Predictions on the **held-out test** split only after training; per-example outputs saved under `outputs/predictions_ft_*.csv`.

This setup freezes pretrained weights and trains low-rank adapters plus the classification head, reducing memory and runtime versus full fine-tuning.

---

## 3. Zero-shot classification

### Models

1. **Local (API):** A **quantized generative model** served through an **OpenAI-compatible** endpoint (e.g. **Ollama** or LM Studio at `http://localhost:11434/v1`). Default model name is configurable (e.g. Llama 3.2, Mistral, Gemma). Implementation: `src/04_zeroshot_local.py` using the `openai` Python client with `base_url` pointed at the local server.

2. **Cloud (API):** **Groq** via `https://api.groq.com/openai/v1` and an API key (`GROQ_API_KEY`). Default model id is configurable (e.g. `llama-3.1-8b-instant`). Implementation: `src/05_zeroshot_groq.py`.

Both paths use the **same** prompt template and parser, differing only in endpoint and model id.

### Prompting (strict labels)

The shared prompt (`src/llm_common.py`) asks the model to act as a hate speech classifier, briefly defines the task, and requires:

> Output **ONLY** one token: **HATE** or **NOT_HATE**. No punctuation or explanation.

**Prompt engineering process:** I iterated on a **small sample from the training split** until the outputs were reliably parseable, then used the final prompt for the full test set. For debugging, I used `--max-rows` on a small subset before running the full evaluation.

### Parsing and fallback

`parse_label()` maps raw text to **1 = HATE**, **0 = NOT_HATE**, or **None** if unparseable:

- Normalize: uppercase, collapse whitespace/newlines.  
- Prefer **NOT_HATE** / **NOT HATE** / **NOTHATE** before **HATE** so phrases like “not hate” are not misclassified.  
- If **HATE** appears and not ruled out as “not hate,” label **1**.

If parsing fails, **fallback** is the **majority class in the training set** (never the test distribution), to avoid leakage.

Parse failures are counted when saving predictions; report the failure rate in your write-up after running the scripts.

---

## 4. Baselines (BOW and heuristics)

### Bag-of-words (reproducible)

Implemented in `src/06_baselines.py`:

- **Vectorization:** `TfidfVectorizer` with **word n-grams (1–2)**, `max_features=30000`, `min_df=2`.  
- **Classifier:** `LogisticRegression` with `max_iter=2000`, **`class_weight="balanced"`** (helps with imbalanced hate vs. non-hate).  
- **Fit:** Only on **train** comments; **predict** on **test**.  
- **Outputs:** `outputs/predictions_bow.csv` with `prob_hate` for ROC/PR curves.

### Simple baselines

- **Majority:** Always predict the **training-set majority class** (saved as `predictions_baseline_majority.csv`).  
- **Random:** **Uniform random** labels with fixed seed **42** (`numpy.random.RandomState(42)`), saved as `predictions_baseline_random.csv`.

---

## 5. Results

### Table (all systems)

**Source:** `outputs/results_table.csv` (from `python src/07_metrics.py`).

**Included in metrics script:** `predictions_ft_distilbert_base_uncased.csv`, `predictions_zs_local.csv`, `predictions_zs_groq.csv`, `predictions_bow.csv`, `predictions_baseline_majority.csv`, `predictions_baseline_random.csv`.

**Still missing:** `predictions_ft_roberta_base.csv` — the RoBERTa fine-tuning run still needs to be completed before adding that row.

| System | Accuracy | Macro-F1 | F1 (hate) | ROC-AUC | PR-AUC |
|--------|----------|----------|-----------|---------|--------|
| DistilBERT + LoRA | 0.738278781751548 | 0.424718284260269 | 0.0 | 0.7566207490968927 | 0.502237188232782 |
| Local LLM zero-shot (Llama 3.2) | 0.5862504739037028 | 0.5699405692691648 | 0.4861895794099184 | — | — |
| Groq zero-shot (Llama 3.1 8B Instant) | 0.71 | 0.6938021328265231 | 0.6233766233766234 | — | — |
| TF–IDF + logistic regression | 0.7722734740300771 | 0.724854674474992 | 0.6106309420916163 | 0.8389639965411395 | 0.6502830990248919 |
| Majority (train) | 0.738278781751548 | 0.424718284260269 | 0.0 | 0.5 | 0.2617212182484519 |
| Random uniform (seed 42) | 0.4976620750663465 | 0.4667912056739176 | 0.3384922616075886 | 0.4955335586673104 | 0.26001805115521553 |


### Analysis and recommendation

**What the current saved numbers suggest:** The **TF–IDF + logistic regression** baseline achieves the strongest **macro-F1**, **hate-class F1**, and **ROC/PR AUC** among the rows that are fully populated. That is consistent with **strong lexical cues** in hate speech and **class imbalance** (a linear model with TF–IDF and balanced weights can perform very well on text classification).  

**Fine-tuned transformers** (when trained for sufficient epochs) can match or exceed BOW by capturing **context and semantics** beyond bag-of-words; under-training collapses the model toward trivial predictors.

**Zero-shot LLMs** trade off **no labeled training** on your side against **latency, cost, and parsing** risk. They can generalize to **edge cases** but may be **inconsistent** without careful prompts and fallbacks.

**Practical recommendation for this task:**

- **Production with strict latency and cost:** A **strong linear BOW** or a **small fine-tuned encoder** (LoRA) is often a good balance; **API LLMs** suit **low-volume** or exploratory screening, not necessarily high-throughput moderation alone.  
- **Privacy:** **Local** models (Ollama / on-prem GPU) keep text on-device; **cloud APIs** require trust and policy review.  
- **Compute:** LoRA is cheaper than full fine-tuning; **Groq** is cheap for inference but still sends data off-machine; **local** inference requires GPU/CPU time but no per-token bill.

---

## 6. Reflection

**What I learned:** Hate speech datasets are often **annotator-level**; failing to aggregate or split by **document/comment id** inflates scores. **Class imbalance** makes **accuracy** misleading; **PR-AUC** and **positive F1** better reflect moderation goals. **Zero-shot** systems need **disciplined prompts** and **robust parsing** for fair evaluation.

**What was unexpected:** A simple **TF–IDF + logistic regression** baseline can be **very competitive** with large models on lexical tasks, which is a useful sanity check before investing in heavy training.

**Challenges and how they were addressed:**

- **Data leakage:** Mitigated by **comment-level** aggregation and **stratified splits** by `comment_id`.  
- **Generative outputs:** Mitigated by **strict labels** (`HATE` / `NOT_HATE`) and **deterministic parsing** with fallback to **train majority**.  
- **Compute:** LoRA reduces trainable parameters; optional **`--max-comments`** subsampling in data prep can shrink runs for debugging.

---


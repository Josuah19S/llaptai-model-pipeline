# LlaptAI Model Pipeline

Training, evaluation and quantization pipeline for **LlaptAI**, a bidirectional
Spanish–Jaqaru NLP model built for the digital revitalization of Jaqaru — an
endangered Aru language spoken in Tupe (Yauyos, Lima, Peru). This repository
implements the machine-learning engineering workflow of the LlaptAI thesis
project using a lightweight **CRISP-ML(Q)** lifecycle with three quality gates.

**Closed scope:** neural translation (`spa_Latn` ↔ `jqr_Latn`) and basic
example/text generation via task prefixes (`[TRADUCIR]`, `[EJEMPLO_USO]`).

## Quality gates (CRISP-ML(Q))

| Gate | Notebook | Purpose |
|------|----------|---------|
| **Q1** | `notebooks/01_q1_data_audit_tokenizer.ipynb` | Data audit: U+0027 apostrophe validation, corpus statistics by `pos`/`entry_type`, SentencePiece coverage analysis, leakage-free stratified split |
| **Q2** | `notebooks/02_q2_train_nllb_lora.ipynb` | Bidirectional LoRA fine-tuning of `facebook/nllb-200-distilled-600M` with early stopping on chrF++, private push to the HF Hub |
| **Q3** | `notebooks/03_q3_eval_and_ct2_export.ipynb` | Multi-metric evaluation on the gold-standard test set, error analysis export, CTranslate2 `int8` conversion |

## Repository structure

```text
llaptai-model-pipeline/
├── .github/workflows/quality-checks.yml  # CI: ruff linting + pytest on src/
├── configs/
│   ├── nllb_lora_config.yaml            # Model, LoRA, task prefixes, training, paths
│   └── eval_config.yaml                 # chrF++/BLEU/ROUGE-L settings and Q3 thresholds
├── data/
│   ├── raw/                             # Raw corpus CSVs (user-provided, gitignored)
│   └── processed/                       # Splits produced by Q1 (gitignored)
├── notebooks/                           # Q1, Q2, Q3 — Colab (T4) and Kaggle ready
├── src/
│   ├── data_prep.py                     # Normalization, stratified split, bidirectional formatting
│   ├── metrics.py                       # chrF++, BLEU, ROUGE-L
│   └── inference_ct2.py                # LlaptAITranslator: CTranslate2 CPU inference
├── tests/test_data_prep.py              # U+0027 normalization + zero-leakage unit tests
└── reports/figures/                     # Generated figures (gitignored except .gitkeep)
```

## Data

Raw data comes from the external corpus repository
[`jaqaru-digital-corpus`](https://github.com/Josuah19S/jaqaru-digital-corpus).
The corpus schema is `id,jqr_raw,jqr,esp_raw,esp,pos,entry_type`, where
`entry_type` ∈ `{lemma, example}` and `pos` is the grammatical category (`s`, `v`, `adj`,
`adv`, `suf`, `pref`, …). `*_raw` columns keep the PDF-provenance text;
`jqr`/`esp` are the cleaned, orthographically normalized versions.
Place the raw CSV files in `data/raw/`; the Q1 notebook
writes the processed splits to `data/processed/`. Both directories are
gitignored.

**Split policy (Q1):** all `lemma` rows go to train; `example` rows are split
80/10/10 stratified by `pos`, with an explicit no-leakage assertion
between train/val/test.

**Jaqaru orthographic conventions (39 phonemes):** the glottal apostrophe is
standardized strictly to `U+0027` (`'`); original prosodic tildes on vowels
(e.g. `ámpara`) are preserved through NFC normalization; phonological
digraphs (`nh`, `ty`, `tr`, `ts`, `sh`, `ll`, `kh`, `ph`, `qh`) are kept
intact.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then fill in HF_TOKEN (and WANDB_API_KEY, optional)
python -m pytest tests -q      # verify the Q1 logic locally
```

The notebooks auto-clone this repository and install `requirements.txt`
when run on Google Colab (GPU T4) or Kaggle. Set `HF_TOKEN` as a secret in
Colab/Kaggle, or in `.env` locally.

## Model and training (Q2)

- **Base model:** `facebook/nllb-200-distilled-600M`.
- **Cross-lingual transfer:** Jaqaru is absent from NLLB-200, but Central
  Aymara (`ayr_Latn`) — its closest Aru relative — is present; fine-tuning
  transfers phonology and morphology through the shared representation space.
- **LoRA (PEFT):** `r=16`, `lora_alpha=32`, `lora_dropout=0.1` over the
  attention projections `q_proj`, `v_proj`, `k_proj`, `o_proj`.
- **Bidirectionality:** labels start with the target-language token, so one
  model serves both directions; task prefixes distinguish translation from
  example generation.
- **Early stopping:** chrF++ on the validation split, patience 5.

## Evaluation (Q3)

| Metric | Scale | Role |
|--------|-------|------|
| **chrF++** (`sacrebleu`, word order 2) | 0–100 | Primary — character n-grams suit Jaqaru's agglutinating morphology |
| **BLEU** (`sacrebleu`, 13a) | 0–100 | Secondary reference |
| **ROUGE-L** (`evaluate`/`rouge_score`) | 0–1 | Secondary reference |

Thresholds live in `configs/eval_config.yaml`. Per-sentence chrF++ error
analysis is exported to `reports/error_analysis.csv`, sorted worst-first.

## CPU inference (CTranslate2)

Q3 converts the merged model to CTranslate2 with `int8` quantization for
fast CPU inference:

```python
from src.inference_ct2 import LlaptAITranslator

translator = LlaptAITranslator("outputs/ct2_model")
translations = translator.translate(["el perro corre"], src_lang="spa_Latn", tgt_lang="jqr_Latn")
```

## Data sovereignty (Principios 5R)

Trained weights are uploaded to a **private** Hugging Face Hub repository
(`private=True`), keeping Jaqaru language data under community control.

## Continuous integration

`.github/workflows/quality-checks.yml` runs `ruff` (linting) and `pytest`
over `src/` and `tests/` on every push and pull request.

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)).
Copyright (c) 2026 Abraham Josue Carbajal Gutierrez — Universidad Nacional
Mayor de San Marcos (UNMSM).

## Citation

If you use this software in your research, cite it using
[`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

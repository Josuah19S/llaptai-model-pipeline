# AGENTS.md — Guía para agentes de código (LlaptAI model pipeline)

> Repo: `llaptai-model-pipeline`. Implementa el ciclo **CRISP-ML(Q)** (puertas Q1/Q2/Q3) para traducción
> neuronal bidireccional **español ↔ jaqaru** (`spa_Latn` ↔ `jqr_Latn`) y generación de ejemplos.
> Este archivo resume cómo trabajar aquí: comandos, estructura, invariantes del dominio y trampas conocidas.

## Comandos rápidos
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ruff check src tests                 # lint (config en ruff.toml: E4/E7/E9/F + UP/RUF, py311)
python -m pytest tests -q            # tests (deben pasar los 13)
```
Los notebooks (`notebooks/01.*`, `02.*`, `03.*`) se ejecutan en **Colab (T4)/Kaggle**; su primera celda clona el repo e instala dependencias.

## Estructura
- `src/data_prep.py` — carga de finales, normalización Unicode, split sin fuga, formateo bidireccional.
- `src/metrics.py` — chrF++ (primaria), BLEU, ROUGE-L. **Claves de salida:** `chrf`, `bleu`, `rouge_l`.
- `src/inference_ct2.py` — `LlaptAITranslator` (CPU) + `download_ct2_model(...)`.
- `configs/nllb_lora_config.yaml` — modelo, LoRA, entrenamiento, rutas, `push_to_hub{hf_repo, ct2_repo, private}`.
- `configs/eval_config.yaml` — métricas y umbrales Q3.
- `notebooks/` — 01 Q1, 02 Q2 (entrenamiento), 03 Q3 (eval + baseline zero-shot + export).
- `docs/literature-findings.md` — hallazgos del estado del arte (OE2) que guían el pipeline.
- `tests/` — pytest. `reports/figures/` (gitignored salvo `.gitkeep`).

## Invariantes del dominio (no romper)
- **Fuente de datos:** los 5 CSV de `jaqaru-digital-corpus/data/final/` copiados manualmente a `data/raw/`. **Kawki excluido** (otra lengua, RAW sin normalizar). Solo `jaqaru-vocabulary.csv` (→ `lemma`) y `jaqaru-digital-corpus.csv` (→ `example`) entrenan; glosas/monolingüe/ortografía son auditoría.
- **Esquema unificado del pipeline:** `id, source, jqr, esp, pos, type, entry_type`. `entry_type ∈ {lemma, example}`; los `lemma` llevan `pos` (sin `type`); los `example` llevan `type` (phrase/sentence/song/riddle, sin `pos`).
- **Ortografía jaqaru:** apóstrofo glotal **U+0027**; tildes prosódicas preservadas (NFC); digrafos `nh, ty, tr, ts, sh, ll, kh, ph, qh`.
- **Prefijos de tarea:** `[TRADUCIR]` (traducción), `[EJEMPLO_USO]` (generación).
- **`jqr_Latn` no existe en NLLB:** se usa **`ayr_Latn`** como proxy. Ids: `spa_Latn=256161`, `ayr_Latn=256018`, `unk=3`.
- **Tokenización NLLB correcta:** input `[lang_fuente] tokens </s>`, labels `[lang_destino] tokens </s>`, con `add_special_tokens=False` y tokens de idioma antepuestos a mano.
- **Split Q1:** 100 % `lemma` a train; `example` 80/10/10 estratificado por `type`, sin fuga entre train/val/test.
- **Q3 reporta baseline zero-shot:** el fine-tuned se compara contra el NLLB base sin ajustar con el mismo protocolo; delta chrF++ negativo = sobreajuste/ruido (A22).

## Trampas conocidas (transformers 5.x)
- **M2M100/NLLB no tiene `o_proj`:** la salida de atención es **`out_proj`** y el feedforward es `fc1`/`fc2`. PEFT **no falla** si un `target_modules` listado no existe (mientras otro coincida) — v0.1/v0.2 entrenaron LoRA solo sobre q/k/v sin advertencia.
- `NllbTokenizer` **no** tiene `lang_code_to_id` → usar `tokenizer.convert_tokens_to_ids(...)`.
- `Seq2SeqTrainingArguments` **no** acepta `warmup_ratio` → usar `warmup_steps`; `eval_strategy` vs `evaluation_strategy` según versión (construir `args` por introspección de firma).
- Tokenizar con `tokenizer(text)` antepone `eng_Latn` (256047) → evitarlo con `add_special_tokens=False`.
- **Decodificación oficial (v0.2.1, veredicto §7.1 de Q3):** greedy (`num_beams=1`) + `no_repeat_ngram_size=3`, **SIN** `repetition_penalty` (el 1.2 de v0.1 castigaba los apóstrofos legítimos de la serie aspirada `''`), `max_new_tokens=256` (48 truncaba el 4.7% de las referencias). En modelos débiles beam search degenera (`acx''acx''…`); `no_repeat_ngram_size=3` basta contra los bucles (0/213).
- El repo del modelo es **privado** → cargar con `token=os.environ['HF_TOKEN']` (Colab Secrets con acceso al notebook).

## Artefactos en Hugging Face (privados)
- `Josuah19/llaptai-nllb-jqr` — modelo fusionado (transformers).
- `Josuah19/llaptai-nllb-jqr-ct2` — CTranslate2 int8 (producción/backend).

## Convenciones de trabajo
- **Idioma:** comentarios, docstrings, celdas markdown y mensajes en **español**; nombres de archivo, identificadores/variables y `README.md` en **inglés**.
- **Indentación:** 2 espacios en `.py`, `.yaml`, `.json` (incluidos notebooks).
- **Identificadores:** inglés. **Mensajes/errores de usuario:** español.
- Tareas pequeñas y verificables; ejecutar `ruff` y `pytest` antes de cerrar un cambio.
- Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`).

## No hacer
- No commitear datos (`data/raw`, `data/processed`) ni secretos (`.env`); están gitignored.
- No hardcodear `HF_TOKEN`/API keys.
- No regenerar los notebooks con `temp/build_notebooks.py` (generador antiguo en inglés y sin `entry_type`).
- No cambiar el esquema sin actualizar `src/data_prep.py`, tests y notebooks Q1.

## Verificación antes de terminar
```bash
ruff check src tests && python -m pytest tests -q
```
Criterio de aceptación (Q3): métricas generadas + `reports/error_analysis.csv` + `outputs/ct2_model` exportado y (opcional) publicado.

"""Inferencia en CPU para el modelo LlaptAI exportado a CTranslate2."""

from __future__ import annotations

import os
from pathlib import Path

import ctranslate2
from transformers import AutoTokenizer

DEFAULT_TOKENIZER = "facebook/nllb-200-distilled-600M"
DEFAULT_PREFIX = "[TRADUCIR]"
# jqr_Latn no existe en NLLB: se usa ayr_Latn (aimara) como proxy de transferencia.
LANG_TOKEN = {"spa_Latn": "spa_Latn", "jqr_Latn": "ayr_Latn"}


def download_ct2_model(repo_id: str, local_dir: str | Path, token: str | None = None) -> str:
  """Descarga (o reutiliza caché) un modelo CT2 desde un repo HF (p. ej. privado)."""
  from huggingface_hub import snapshot_download

  return snapshot_download(
    repo_id=repo_id, local_dir=str(local_dir), token=token or os.environ.get("HF_TOKEN")
  )


class LlaptAITranslator:
  """Envoltorio sobre un modelo NLLB int8 de CTranslate2 para inferencia spa<->jqr.

  Construye manualmente la secuencia ``[lang_fuente] tokens </s>`` (sin depender
  de ``tokenizer.src_lang``) y fuerza ``[lang_destino]`` como prefijo de
  decodificación, replicando la convención de entrenamiento.
  """

  def __init__(
    self,
    model_dir: str | Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    device: str = "cpu",
    compute_type: str = "int8",
  ) -> None:
    self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, token=os.environ.get("HF_TOKEN"))
    self.translator = ctranslate2.Translator(
      str(model_dir), device=device, compute_type=compute_type
    )

  def translate(
    self,
    texts: str | list[str],
    src_lang: str = "spa_Latn",
    tgt_lang: str = "jqr_Latn",
    task_prefix: str = DEFAULT_PREFIX,
    max_batch_size: int = 16,
    max_decoding_length: int = 256,
  ) -> list[str]:
    """Traduce una cadena o una lista de cadenas de src_lang a tgt_lang."""
    if isinstance(texts, str):
      texts = [texts]
    eos = self.tokenizer.eos_token
    token_lists = []
    for t in texts:
      prompt = f"{task_prefix} {t}".strip() if task_prefix else t
      ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
      token_lists.append(
        [LANG_TOKEN[src_lang], *self.tokenizer.convert_ids_to_tokens(ids), eos]
      )
    results = self.translator.translate_batch(
      token_lists,
      target_prefix=[[LANG_TOKEN[tgt_lang]]] * len(token_lists),
      max_batch_size=max_batch_size,
      max_decoding_length=max_decoding_length,
      # Decodificación oficial v0.2.1 (veredicto §7.1 de Q3): greedy con
      # no_repeat_ngram_size=3, sin repetition_penalty (castigaba los apóstrofos
      # legítimos de la serie aspirada '') — paridad con lo evaluado en HF.
      beam_size=1,
      no_repeat_ngram_size=3,
    )
    # hypotheses[0][0] es el token de idioma destino forzado; se descarta antes de decodificar
    return [self.tokenizer.convert_tokens_to_string(r.hypotheses[0][1:]) for r in results]

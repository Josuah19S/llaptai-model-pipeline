"""Inferencia en CPU para el modelo LlaptAI exportado a CTranslate2."""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

import ctranslate2
from transformers import AutoTokenizer

DEFAULT_TOKENIZER = "facebook/nllb-200-distilled-600M"
DEFAULT_PREFIX = "[TRADUCIR]"


class LlaptAITranslator:
  """Envoltorio sobre un modelo NLLB int8 de CTranslate2 para inferencia spa<->jqr.

  El tokenizador es el SentencePiece de NLLB-200 (los prefijos de tarea son
  texto plano antepuesto a la fuente, así que no hace falta cambiar el
  tokenizador). El token del idioma destino se fuerza como prefijo de
  decodificación, replicando la convención de entrenamiento en la que las
  etiquetas empiezan con el token de idioma.
  """

  def __init__(
    self,
    model_dir: str | Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    device: str = "cpu",
    compute_type: str = "int8",
  ) -> None:
    self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    self.translator = ctranslate2.Translator(
      str(model_dir), device=device, compute_type=compute_type
    )

  def translate(
    self,
    texts: Union[str, List[str]],
    src_lang: str = "spa_Latn",
    tgt_lang: str = "jqr_Latn",
    task_prefix: str = DEFAULT_PREFIX,
    max_batch_size: int = 16,
    max_decoding_length: int = 256,
  ) -> List[str]:
    """Traduce una cadena o una lista de cadenas de src_lang a tgt_lang."""
    if isinstance(texts, str):
      texts = [texts]
    self.tokenizer.src_lang = src_lang
    prompts = [f"{task_prefix} {t}".strip() if task_prefix else t for t in texts]
    token_lists = [
      self.tokenizer.convert_ids_to_tokens(self.tokenizer(p)["input_ids"])
      for p in prompts
    ]
    results = self.translator.translate_batch(
      token_lists,
      target_prefix=[[tgt_lang]] * len(token_lists),
      max_batch_size=max_batch_size,
      max_decoding_length=max_decoding_length,
    )
    # hypotheses[0][0] es el token de idioma destino forzado; se descarta antes de decodificar
    return [self.tokenizer.convert_tokens_to_string(r.hypotheses[0][1:]) for r in results]

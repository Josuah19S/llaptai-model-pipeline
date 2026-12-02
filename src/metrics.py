"""Métricas de evaluación estandarizadas para LlaptAI (Q3).

chrF++ (con orden de palabras 2) es la métrica principal: los n-gramas de
caracteres son mucho más estables que los de palabras para una lengua
aglutinante y de bajos recursos como el jaqaru. BLEU y ROUGE-L se reportan
como referencias secundarias.
"""

from __future__ import annotations

from typing import Dict, List

import evaluate
import sacrebleu

_rouge = None


def compute_chrf(predictions: List[str], references: List[str]) -> float:
  """chrF++ de corpus (0-100) con orden de palabras 2, según Popovic (2015)."""
  return sacrebleu.corpus_chrf(predictions, [references], word_order=2).score


def sentence_chrf(prediction: str, references: List[str]) -> float:
  """chrF++ (0-100) de una sola oración; se usa para el análisis de errores."""
  return sacrebleu.sentence_chrf(prediction, references, word_order=2).score


def compute_bleu(predictions: List[str], references: List[str]) -> float:
  """BLEU de corpus (0-100) con el tokenizador estándar 13a."""
  return sacrebleu.corpus_bleu(predictions, [references], tokenize="13a").score


def compute_rouge_l(predictions: List[str], references: List[str]) -> float:
  """ROUGE-L F1 (0-1) mediante la implementación rouge de ``evaluate``."""
  global _rouge
  if _rouge is None:
    _rouge = evaluate.load("rouge")
  result = _rouge.compute(
    predictions=predictions, references=references, rouge_types=["rougeL"]
  )
  return float(result["rougeL"])


def evaluate_all(predictions: List[str], references: List[str]) -> Dict[str, float]:
  """Calcula la suite completa de métricas de Q3.

  Devuelve ``{"chrf": ..., "bleu": ..., "rougeL": ...}`` con chrF++ y BLEU en
  escala 0-100 y ROUGE-L en escala 0-1.
  """
  return {
    "chrf": compute_chrf(predictions, references),
    "bleu": compute_bleu(predictions, references),
    "rougeL": compute_rouge_l(predictions, references),
  }

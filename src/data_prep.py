"""Preparación de datos para el corpus paralelo español–jaqaru de LlaptAI.

Implementa la etapa Q1 del ciclo CRISP-ML(Q): normalización Unicode que
impone la convención ortográfica del jaqaru (apóstrofo glotal estrictamente
U+0027, tildes prosódicas originales conservadas sobre las vocales),
partición estratificada sin fuga de datos y formateo bidireccional con
prefijos de tarea.
"""

from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Dict, List, TypedDict

import numpy as np
import pandas as pd

# Codepoints tipo apóstrofo observados en texto jaqaru crudo; todos se
# mapean al U+0027 canónico durante la normalización.
NON_CANONICAL_APOSTROPHES: str = (
    "ʼ"  # apóstrofo de letra modificadora
    "‘"  # comilla simple de apertura
    "’"  # comilla simple de cierre
    "‛"  # comilla simple alta invertida
    "´"  # acento agudo (usado como apóstrofo en algunas fuentes)
    "′"  # prima
)

TASK_TRANSLATE = "[TRADUCIR]"
TASK_EXAMPLE = "[EJEMPLO_USO]"

REQUIRED_COLUMNS = ("id", "jqr_raw", "jqr", "esp_raw", "esp", "pos", "entry_type")
VALID_ENTRY_TYPES = ("lemma", "example")

Splits = Dict[str, pd.DataFrame]


class ParallelRow(TypedDict):
  """Un ejemplo listo para el modelo, con su prefijo de tarea y par de idiomas."""

  task: str
  prefix: str
  source: str
  target: str
  src_lang: str
  tgt_lang: str


def normalize_text(text: str) -> str:
  """Devuelve ``text`` normalizado a la convención ortográfica de LlaptAI.

  Aplica NFC (que compone las tildes combinantes sobre sus vocales, p. ej.
  ``"a" + "\\u0301"`` pasa a ``"á"``, de modo que las tildes prosódicas
  sobreviven intactas), mapea toda variante de apóstrofo a U+0027 y colapsa
  las secuencias de espacios en blanco.
  """
  text = unicodedata.normalize("NFC", str(text))
  text = text.translate(str.maketrans({c: "'" for c in NON_CANONICAL_APOSTROPHES}))
  return re.sub(r"\s+", " ", text).strip()


def count_non_canonical_apostrophes(text: str) -> int:
  """Cuenta los codepoints tipo apóstrofo que violan la convención U+0027."""
  return sum(text.count(c) for c in NON_CANONICAL_APOSTROPHES)


def load_corpus(csv_path: str | Path) -> pd.DataFrame:
  """Carga el CSV del corpus e impone la convención ortográfica de LlaptAI.

  Espera ``id, jqr_raw, jqr, esp_raw, esp, pos, entry_type``. Las columnas
  ``*_raw`` se conservan intactas como procedencia; ``jqr`` y ``esp`` se
  normalizan (apóstrofos U+0027, tildes NFC). Se descartan las filas con el
  lado jaqaru o español vacío. ``entry_type`` debe ser ``lemma`` o ``example``.
  """
  df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
  missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
  if missing:
    raise ValueError(f"al corpus le faltan columnas requeridas: {missing}")
  invalid = sorted(set(df["entry_type"]) - set(VALID_ENTRY_TYPES))
  if invalid:
    raise ValueError(f"valores de 'entry_type' no válidos {invalid}; se esperaba {VALID_ENTRY_TYPES}")
  df = df[(df["jqr"].str.len() > 0) & (df["esp"].str.len() > 0)].copy()
  df["jqr"] = df["jqr"].map(normalize_text)
  df["esp"] = df["esp"].map(normalize_text)
  return df.reset_index(drop=True)


def stratified_split(
  df: pd.DataFrame,
  seed: int = 42,
  val_size: float = 0.1,
  test_size: float = 0.1,
) -> Splits:
  """Particiona el corpus sin fuga de datos.

  Política Q1: toda fila ``lemma`` va a train (el conocimiento léxico debe
  verse completo durante el entrenamiento); las filas ``example`` se reparten
  80/10/10, estratificadas por ``pos`` para que las categorías gramaticales
  queden balanceadas entre train/val/test.
  """
  rng = np.random.default_rng(seed)
  parts: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
  examples = df[df["entry_type"] == "example"]
  for _, group in examples.groupby("pos", sort=True):
    order = rng.permutation(group.index.to_numpy())
    n_test = int(round(len(order) * test_size))
    n_val = int(round(len(order) * val_size))
    parts["test"].extend(order[:n_test].tolist())
    parts["val"].extend(order[n_test : n_test + n_val].tolist())
    parts["train"].extend(order[n_test + n_val :].tolist())
  parts["train"].extend(df[df["entry_type"] == "lemma"].index.to_numpy().tolist())
  return {name: df.loc[sorted(idx)] for name, idx in parts.items()}


def assert_no_leakage(splits: Splits) -> None:
  """Lanza AssertionError si alguna fila aparece en dos splits distintos."""
  ids = {name: set(part.index) for name, part in splits.items()}
  for a, b in combinations(sorted(ids), 2):
    shared = ids[a] & ids[b]
    assert not shared, f"fuga de datos entre {a} y {b}: {len(shared)} filas compartidas"


def format_bidirectional(df: pd.DataFrame) -> pd.DataFrame:
  """Expande cada fila del corpus en ejemplos bidireccionales con prefijo de tarea.

  Cada fila genera dos pares ``[TRADUCIR]`` (spa->jqr y jqr->spa). Las filas
  ``example`` generan además un par ``[EJEMPLO_USO]`` (prompt en español ->
  oración de ejemplo en jaqaru): el esquema del corpus no tiene un enlace
  explícito lema-ejemplo, así que el lado español sirve como prompt de
  generación.
  """
  rows: List[ParallelRow] = []
  for _, r in df.iterrows():
    rows.append(ParallelRow(
      task="translate_spa_jqr", prefix=TASK_TRANSLATE,
      source=r["esp"], target=r["jqr"],
      src_lang="spa_Latn", tgt_lang="jqr_Latn",
    ))
    rows.append(ParallelRow(
      task="translate_jqr_spa", prefix=TASK_TRANSLATE,
      source=r["jqr"], target=r["esp"],
      src_lang="jqr_Latn", tgt_lang="spa_Latn",
    ))
    if r["entry_type"] == "example":
      rows.append(ParallelRow(
        task="example_usage", prefix=TASK_EXAMPLE,
        source=r["esp"], target=r["jqr"],
        src_lang="spa_Latn", tgt_lang="jqr_Latn",
      ))
  return pd.DataFrame(rows)


def save_processed(splits: Splits, out_dir: str | Path) -> Dict[str, Path]:
  """Escribe cada split como CSV plano y como CSV bidireccional listo para el modelo.

  Devuelve un mapeo de nombre de split a la ruta del CSV plano.
  """
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written: Dict[str, Path] = {}
  for name, split_df in splits.items():
    flat_path = out_dir / f"{name}.csv"
    split_df.to_csv(flat_path, index=False)
    format_bidirectional(split_df).to_csv(out_dir / f"{name}_bidirectional.csv", index=False)
    written[name] = flat_path
  return written

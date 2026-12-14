"""Preparación de datos para el corpus paralelo español-jaqaru de LlaptAI.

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
from typing import TypedDict

import numpy as np
import pandas as pd

# Codepoints tipo apóstrofo observados en texto jaqaru crudo; todos se
# mapean al U+0027 canónico durante la normalización. Se construyen por
# codepoint para no incrustar caracteres Unicode ambiguos en el código.
NON_CANONICAL_APOSTROPHES: str = "".join(
  chr(cp) for cp in (0x02BC, 0x2018, 0x2019, 0x201B, 0x00B4, 0x2032)
)

TASK_TRANSLATE = "[TRADUCIR]"
TASK_EXAMPLE = "[EJEMPLO_USO]"


def _content_key(jqr: str, esp: str) -> tuple[str, str]:
  """Clave de contenido de un par: NFKC + minúsculas (convención de dedup)."""
  def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().strip()
  return (norm(jqr), norm(esp))

# Finales del corpus (jaqaru-digital-corpus/data/final/); el kawki queda
# excluido: es otra lengua y sus archivos están sin normalizar.
FINAL_VOCABULARY = "jaqaru-vocabulary.csv"       # id,source,jqr,esp,pos -> lemma
FINAL_PARALLEL = "jaqaru-digital-corpus.csv"     # id,source,jqr,esp,type -> example
FINAL_GLOSS = "jaqaru-gloss.csv"                 # auxiliar: glosas morfológicas (no paralelo)
FINAL_MONOLINGUAL = "jaqaru-monolingual.csv"     # auxiliar: monolingüe (no paralelo)
FINAL_ORTOGRAPHY = "jaqaru-ortography.csv"       # auditoría: alfabeto oficial (39 grafemas)
FINAL_FILES = (
  FINAL_VOCABULARY, FINAL_PARALLEL, FINAL_GLOSS, FINAL_MONOLINGUAL, FINAL_ORTOGRAPHY,
)

VOCABULARY_COLUMNS = ("id", "source", "jqr", "esp", "pos")
PARALLEL_COLUMNS = ("id", "source", "jqr", "esp", "type")

# Esquema unificado que consume el pipeline (Q1): procedencia conservada.
UNIFIED_COLUMNS = ("id", "source", "jqr", "esp", "pos", "type", "entry_type")

Splits = dict[str, pd.DataFrame]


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


def _read_final(raw_dir: str | Path, filename: str, required: tuple[str, ...]) -> pd.DataFrame:
  """Lee un CSV final del corpus validando sus columnas requeridas."""
  path = Path(raw_dir) / filename
  if not path.exists():
    raise FileNotFoundError(
      f"falta {filename}: copia los 5 CSV de jaqaru-digital-corpus/data/final/ a {raw_dir}"
    )
  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  missing = [c for c in required if c not in df.columns]
  if missing:
    raise ValueError(f"a {filename} le faltan columnas requeridas: {missing}")
  return df


def load_finals(raw_dir: str | Path) -> pd.DataFrame:
  """Carga los finales paralelos y los unifica en el esquema del pipeline.

  ``jaqaru-vocabulary.csv`` aporta las filas ``lemma`` (con ``pos``) y
  ``jaqaru-digital-corpus.csv`` las ``example`` (con ``type``); el kawki y los
  auxiliares (glosas, monolingüe, ortografía) no entran al entrenamiento.
  ``jqr``/``esp`` se normalizan (apóstrofos U+0027, tildes NFC) y se descartan
  los pares con un lado vacío.
  """
  vocabulary = _read_final(raw_dir, FINAL_VOCABULARY, VOCABULARY_COLUMNS)
  parallel = _read_final(raw_dir, FINAL_PARALLEL, PARALLEL_COLUMNS)
  lemmas = vocabulary.assign(entry_type="lemma", type="")
  examples = parallel.assign(entry_type="example", pos="")
  df = pd.concat([lemmas, examples], ignore_index=True)
  df = df[(df["jqr"].str.len() > 0) & (df["esp"].str.len() > 0)].copy()
  df["jqr"] = df["jqr"].map(normalize_text)
  df["esp"] = df["esp"].map(normalize_text)
  return df.reset_index(drop=True)[list(UNIFIED_COLUMNS)]


def stratified_split(
  df: pd.DataFrame,
  seed: int = 42,
  val_size: float = 0.1,
  test_size: float = 0.1,
) -> Splits:
  """Particiona el corpus sin fuga de datos.

  Política Q1: toda fila ``lemma`` va a train (el conocimiento léxico debe
  verse completo durante el entrenamiento); las filas ``example`` se reparten
  80/10/10, estratificadas por ``type`` (phrase/sentence/song/riddle) para
  que los tipos de ejemplo queden balanceados entre train/val/test.
  """
  rng = np.random.default_rng(seed)
  parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
  examples = df[df["entry_type"] == "example"]
  for _, group in examples.groupby("type", sort=True):
    order = rng.permutation(group.index.to_numpy())
    n_test = round(len(order) * test_size)
    n_val = round(len(order) * val_size)
    parts["test"].extend(order[:n_test].tolist())
    parts["val"].extend(order[n_test : n_test + n_val].tolist())
    parts["train"].extend(order[n_test + n_val :].tolist())
  parts["train"].extend(df[df["entry_type"] == "lemma"].index.to_numpy().tolist())

  # Sin fuga de CONTENIDO: un ejemplo de val/test cuyo par (jqr, esp) ya está
  # en train (p. ej. coincide con un lema de Belleza) se mueve a train — el
  # modelo lo vio en entrenamiento y su métrica saldría inflada (hallazgo del
  # run v0.3: 15 en val y 11 en test coincidían con lemas).
  claves_train = {_content_key(df.at[i, "jqr"], df.at[i, "esp"]) for i in parts["train"]}
  movidos = {}
  for nombre in ("val", "test"):
    quedan = []
    for i in parts[nombre]:
      if _content_key(df.at[i, "jqr"], df.at[i, "esp"]) in claves_train:
        parts["train"].append(i)
        movidos[nombre] = movidos.get(nombre, 0) + 1
      else:
        quedan.append(i)
    parts[nombre] = quedan
  if movidos:
    print(f"fuga de contenido movida a train: {movidos}")
  return {name: df.loc[sorted(idx)] for name, idx in parts.items()}


def assert_no_leakage(splits: Splits) -> None:
  """Lanza AssertionError si una fila o un CONTENIDO aparece en dos splits."""
  ids = {name: set(part.index) for name, part in splits.items()}
  for a, b in combinations(sorted(ids), 2):
    shared = ids[a] & ids[b]
    assert not shared, f"fuga de datos entre {a} y {b}: {len(shared)} filas compartidas"
    claves_a = {_content_key(r["jqr"], r["esp"]) for _, r in splits[a].iterrows()}
    claves_b = {_content_key(r["jqr"], r["esp"]) for _, r in splits[b].iterrows()}
    shared_content = claves_a & claves_b
    assert not shared_content, (
      f"fuga de contenido entre {a} y {b}: {len(shared_content)} pares repetidos"
    )


def format_bidirectional(df: pd.DataFrame) -> pd.DataFrame:
  """Expande cada fila del corpus en ejemplos bidireccionales con prefijo de tarea.

  Cada fila genera dos pares ``[TRADUCIR]`` (spa->jqr y jqr->spa). Las filas
  ``example`` generan además un par ``[EJEMPLO_USO]`` (prompt en español ->
  oración de ejemplo en jaqaru): el esquema del corpus no tiene un enlace
  explícito lema-ejemplo, así que el lado español sirve como prompt de
  generación.
  """
  rows: list[ParallelRow] = []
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


def save_processed(splits: Splits, out_dir: str | Path) -> dict[str, Path]:
  """Escribe cada split como CSV plano y como CSV bidireccional listo para el modelo.

  Devuelve un mapeo de nombre de split a la ruta del CSV plano.
  """
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written: dict[str, Path] = {}
  for name, split_df in splits.items():
    flat_path = out_dir / f"{name}.csv"
    split_df.to_csv(flat_path, index=False)
    format_bidirectional(split_df).to_csv(out_dir / f"{name}_bidirectional.csv", index=False)
    written[name] = flat_path
  return written

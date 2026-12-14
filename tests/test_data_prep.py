"""Pruebas unitarias de la preparación de datos Q1: normalización U+0027, carga de finales y splits sin fuga."""

import pandas as pd
import pytest

from src.data_prep import (
  FINAL_PARALLEL,
  FINAL_VOCABULARY,
  NON_CANONICAL_APOSTROPHES,
  assert_no_leakage,
  count_non_canonical_apostrophes,
  format_bidirectional,
  load_finals,
  normalize_text,
  stratified_split,
)

EXAMPLE_TYPES = ("phrase", "sentence", "song", "riddle")


def _toy_corpus(n_examples_per_type: int = 10) -> pd.DataFrame:
  """Construye un corpus pequeño con el esquema unificado de los finales."""
  rows = []
  i = 0
  for type_ in EXAMPLE_TYPES:
    for _ in range(n_examples_per_type):
      i += 1
      jqr, esp = f"jqr ejemplo {i}", f"es ejemplo {i}"
      rows.append({
        "id": f"e{i}", "source": "belleza-vocabulario", "jqr": jqr, "esp": esp,
        "pos": "", "type": type_, "entry_type": "example",
      })
  for pos in ("s", "v", "suf"):
    i += 1
    jqr, esp = f"jqr lema {i}", f"es lema {i}"
    rows.append({
      "id": f"l{i}", "source": "belleza-vocabulario", "jqr": jqr, "esp": esp,
      "pos": pos, "type": "", "entry_type": "lemma",
    })
  return pd.DataFrame(rows)


def _write_finals(tmp_path) -> None:
  """Escribe versiones mínimas de los dos CSV finales paralelos."""
  vocabulary = pd.DataFrame([
    {"id": "a-001", "source": "belleza-vocabulario", "jqr": "uta", "esp": "casa", "pos": "s"},
    {"id": "a-002", "source": "belleza-vocabulario", "jqr": "jayasa", "esp": "vieja", "pos": "adj"},
  ])
  parallel = pd.DataFrame([
    {"id": "a-001_f", "source": "belleza-vocabulario", "jqr": "jayasa uta", "esp": "casa vieja", "type": "phrase"},
    {"id": "tt-001", "source": "belleza-tiktok", "jqr": "allin uta", "esp": "bonita casa", "type": "phrase"},
  ])
  vocabulary.to_csv(tmp_path / FINAL_VOCABULARY, index=False)
  parallel.to_csv(tmp_path / FINAL_PARALLEL, index=False)


def test_all_apostrophe_variants_become_u0027():
  for variant in NON_CANONICAL_APOSTROPHES:
    assert normalize_text(f"ma{variant}khána") == "ma'khána"


def test_vowel_tildes_are_preserved():
  assert normalize_text("ámpara") == "ámpara"
  assert normalize_text("ámpara") == "ámpara"


def test_whitespace_is_collapsed():
  assert normalize_text("  hola   mundo  ") == "hola mundo"


def test_count_non_canonical_apostrophes():
  ambiguous = "a" + chr(0x2019) + "b" + chr(0x02BC) + "c'"
  assert count_non_canonical_apostrophes(ambiguous) == 2
  assert count_non_canonical_apostrophes("ma'khána") == 0


def test_load_finals_maps_entry_types(tmp_path):
  _write_finals(tmp_path)
  df = load_finals(tmp_path)
  # vocabulary -> lemma (con pos, sin type); digital-corpus -> example (con type, sin pos).
  assert list(df.columns) == ["id", "source", "jqr", "esp", "pos", "type", "entry_type"]
  lemmas = df[df["entry_type"] == "lemma"]
  examples = df[df["entry_type"] == "example"]
  assert len(lemmas) == 2 and lemmas["pos"].ne("").all() and lemmas["type"].eq("").all()
  assert len(examples) == 2 and examples["type"].ne("").all() and examples["pos"].eq("").all()


def test_load_finals_requires_schema(tmp_path):
  bad = tmp_path / FINAL_VOCABULARY
  bad.write_text("id,jqr\n1,hola", encoding="utf-8")
  (tmp_path / FINAL_PARALLEL).write_text(
    "id,source,jqr,esp,type\nx,s,j,e,phrase", encoding="utf-8"
  )
  with pytest.raises(ValueError):
    load_finals(tmp_path)


def test_load_finals_missing_file(tmp_path):
  with pytest.raises(FileNotFoundError):
    load_finals(tmp_path)


def test_split_has_no_leakage():
  splits = stratified_split(_toy_corpus(), seed=7)
  assert_no_leakage(splits)


def test_all_lemmas_go_to_train():
  df = _toy_corpus()
  splits = stratified_split(df, seed=7)
  n_lemas = int((df["entry_type"] == "lemma").sum())
  assert int((splits["train"]["entry_type"] == "lemma").sum()) == n_lemas
  assert not splits["val"]["entry_type"].eq("lemma").any()
  assert not splits["test"]["entry_type"].eq("lemma").any()


def test_example_split_proportions():
  df = _toy_corpus()
  splits = stratified_split(df, seed=7)
  n_ejemplo = int((df["entry_type"] == "example").sum())
  assert abs(len(splits["test"]) / n_ejemplo - 0.1) < 0.05
  assert abs(len(splits["val"]) / n_ejemplo - 0.1) < 0.05


def test_split_stratifies_by_type():
  df = _toy_corpus()
  splits = stratified_split(df, seed=7)
  # Con 10 ejemplos por tipo, cada tipo debe aparecer al menos una vez en test.
  for type_ in EXAMPLE_TYPES:
    assert (splits["test"]["type"] == type_).any(), f"falta el tipo {type_} en test"


def test_split_is_deterministic():
  a = stratified_split(_toy_corpus(), seed=7)
  b = stratified_split(_toy_corpus(), seed=7)
  assert all(list(a[k].index) == list(b[k].index) for k in a)


def test_content_overlap_moves_to_train():
  # regresión del run v0.3: un ejemplo cuyo (jqr, esp) coincide con un lema
  # (que va 100% a train) NO puede quedar en val/test — se mueve a train.
  df = _toy_corpus()
  # lema en train + ejemplo idéntico (distinto id, como en el corpus real)
  df = pd.concat([df, pd.DataFrame([
    {"id": "l99", "source": "belleza-vocabulario", "jqr": "tz'ina", "esp": "silencio",
     "pos": "s", "type": "", "entry_type": "lemma"},
    {"id": "tt-99", "source": "belleza-tiktok", "jqr": "tz'ina", "esp": "silencio",
     "pos": "", "type": "phrase", "entry_type": "example"},
  ])], ignore_index=True)
  splits = stratified_split(df, seed=7)
  assert_no_leakage(splits)  # ahora TAMBIÉN a nivel de contenido
  par = (df["jqr"] == "tz'ina") & (df["esp"] == "silencio")
  for nombre in ("val", "test"):
    assert not splits[nombre].index.isin(df[par].index).any(), \
      f"el ejemplo duplicado quedó en {nombre}"
  assert splits["train"].index.isin(df[par].index).any()


def test_bidirectional_format_prefixes():
  df = _toy_corpus(n_examples_per_type=2)
  formatted = format_bidirectional(df)
  n_ejemplo = int((df["entry_type"] == "example").sum())
  assert set(formatted["prefix"]) == {"[TRADUCIR]", "[EJEMPLO_USO]"}
  assert len(formatted) == 2 * len(df) + n_ejemplo
  assert formatted["target"].str.len().gt(0).all()

"""Pruebas unitarias de la preparación de datos Q1: normalización U+0027 y splits sin fuga."""

import pandas as pd
import pytest

from src.data_prep import (
  NON_CANONICAL_APOSTROPHES,
  assert_no_leakage,
  count_non_canonical_apostrophes,
  format_bidirectional,
  load_corpus,
  normalize_text,
  stratified_split,
)


def _toy_corpus(n_examples_per_cat: int = 10) -> pd.DataFrame:
  """Construye un corpus pequeño con el esquema ``id,jqr_raw,jqr,esp_raw,esp,pos,entry_type``."""
  rows = []
  i = 0
  for pos in ("s", "v", "adj"):
    for _ in range(n_examples_per_cat):
      i += 1
      jqr, esp = f"jqr ejemplo {i}", f"es ejemplo {i}"
      rows.append({
        "id": f"e{i}", "jqr_raw": jqr, "jqr": jqr,
        "esp_raw": esp, "esp": esp, "pos": pos, "entry_type": "example",
      })
  for pos in ("s", "v", "suf"):
    i += 1
    jqr, esp = f"jqr lema {i}", f"es lema {i}"
    rows.append({
      "id": f"l{i}", "jqr_raw": jqr, "jqr": jqr,
      "esp_raw": esp, "esp": esp, "pos": pos, "entry_type": "lemma",
    })
  return pd.DataFrame(rows)


def test_all_apostrophe_variants_become_u0027():
  for variant in NON_CANONICAL_APOSTROPHES:
    assert normalize_text(f"ma{variant}khána") == "ma'khána"


def test_vowel_tildes_are_preserved():
  assert normalize_text("ámpara") == "ámpara"
  assert normalize_text("ámpara") == "ámpara"


def test_whitespace_is_collapsed():
  assert normalize_text("  hola   mundo  ") == "hola mundo"


def test_count_non_canonical_apostrophes():
  ambiguous = "a" + chr(0x2019) + "b" + chr(0x02BC) + "c'"
  assert count_non_canonical_apostrophes(ambiguous) == 2
  assert count_non_canonical_apostrophes("ma'khána") == 0


def test_load_corpus_requires_schema(tmp_path):
  path = tmp_path / "bad.csv"
  path.write_text("id,jqr_raw\n1,hola", encoding="utf-8")
  with pytest.raises(ValueError):
    load_corpus(path)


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


def test_split_is_deterministic():
  a = stratified_split(_toy_corpus(), seed=7)
  b = stratified_split(_toy_corpus(), seed=7)
  assert all(list(a[k].index) == list(b[k].index) for k in a)


def test_bidirectional_format_prefixes():
  df = _toy_corpus(n_examples_per_cat=2)
  formatted = format_bidirectional(df)
  n_ejemplo = int((df["entry_type"] == "example").sum())
  assert set(formatted["prefix"]) == {"[TRADUCIR]", "[EJEMPLO_USO]"}
  assert len(formatted) == 2 * len(df) + n_ejemplo
  assert formatted["target"].str.len().gt(0).all()

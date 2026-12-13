# Tests de Tukinaaki v0.1 (tokenizador híbrido jaqaru).
# Requieren el tokenizer NLLB en cache o red; se saltan si no está disponible
# (CI sin red no debe fallar por esto).
import pytest

from src.tukinaaki import (
  SERIES,
  build_tokenizer,
  extend_series,
  measure,
  tokenizer_json_base,
)


def _nllb_disponible():
  try:
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M')
    return True
  except Exception:
    return False


pytestmark = pytest.mark.skipif(not _nllb_disponible(),
                                reason='tokenizer NLLB no disponible (sin red/cache)')

PALABRAS_SERIES = ["uk''ap''a", "p''ak''u", "juncx'u", "tz'iqa", "namp'a"]


def test_series_fusionan_y_roundtrip():
  base = build_tokenizer(tokenizer_json_base())
  tuk = build_tokenizer(extend_series(tokenizer_json_base()))
  mejoras = 0
  for w in PALABRAS_SERIES:
    ids = tuk.encode(w, add_special_tokens=False).ids
    # roundtrip: la palabra debe decodificar exacta
    assert tuk.decode(ids).strip() == w, f'roundtrip roto: {w}'
    # las series no pueden fragmentar MÁS que el baseline (en juncx'u el merge
    # base 'unc' consume la c antes de formar cx: igual, no peor)
    n_base = len(base.encode(w, add_special_tokens=False).ids)
    assert len(ids) <= n_base, f'{w}: {len(ids)} piezas vs {n_base} del baseline'
    mejoras += len(ids) < n_base
  assert mejoras >= 3, 'las series deben fusionar en la mayoría de los casos'


def test_series_en_vocab():
  tuk = build_tokenizer(extend_series(tokenizer_json_base()))
  vocab = tuk.get_vocab()
  for s in SERIES:
    assert s in vocab, f'falta la serie {s!r} en el vocabulario'


def test_espanol_intacto():
  base = build_tokenizer(tokenizer_json_base())
  tuk = build_tokenizer(extend_series(tokenizer_json_base()))
  frase = "el zorro come sandía en la hacienda"
  a = base.encode(frase, add_special_tokens=False).ids
  b = tuk.encode(frase, add_special_tokens=False).ids
  assert a == b, 'el español cambió de tokenización con Tukinaaki'


def test_measure_reporta_rotos_del_baseline():
  # gate de roundtrip: measure debe detectar las roturas (las del baseline
  # NLLB puro, p. ej. ordinales '1º', no pueden aumentar con Tukinaaki)
  base = build_tokenizer(tokenizer_json_base())
  tuk = build_tokenizer(extend_series(tokenizer_json_base()))
  words = [*PALABRAS_SERIES, "1º", "2º"]
  freqs = {w: 1 for w in words}
  m0 = measure(base, words, freqs)
  m1 = measure(tuk, words, freqs)
  assert not (set(m1['roundtrip_broken']) - set(m0['roundtrip_broken'])), \
    'Tukinaaki rompe palabras que el baseline no rompía'

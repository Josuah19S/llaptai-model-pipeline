# Tukinaaki v0.1 — jaqaru hybrid tokenizer (tukin 'token' + naaki 'separar').
# Extends the NLLB-200 BPE (tokenizer.json) with the glottalized ('x') and
# aspirated ('x''') series of the official alphabet and, optionally, with merges
# of the most frequent piece pairs of the jaqaru corpus.
#
# Why NOT add_tokens: the added-token matcher splits the word into chunks and
# each chunk gets the Metaspace ▁ prefix → broken roundtrip ("uk''ap''a"
# decodes as "uk'' ap'' a"). The BPE extension (vocab + merges) respects real
# word boundaries: verified with a roundtrip gate over the whole corpus vocab.
#
# transformers 5.x no longer uses SentencePiece at runtime: NllbTokenizer wraps
# a `tokenizers` BPE; this module edits that BPE.
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from transformers import AutoTokenizer

NLLB = 'facebook/nllb-200-distilled-600M'
BASES = ('p', 't', 'k', 'q', 'ch', 'tx', 'cx', 'tz')
SERIES = [b + a for b in BASES for a in ("'", "''")]


def tokenizer_json_base():
  """The live NLLB tokenizer.json as a dict (no cache-path dependency)."""
  tok = AutoTokenizer.from_pretrained(NLLB)
  return json.loads(tok._tokenizer.to_str())


def extend_series(tj):
  """Add vocab+merges for the glottalized/aspirated series (top priority).

  Merge chain per base b: (t,x)->tx if missing, (b,')->b', (b',')->b'', plus
  the ▁ variants for word-initial position. Merges are inserted at the FRONT
  of the list (in BPE, earlier = higher priority). Format: [a, b] pairs, as
  serialized by tokenizers (to_str).
  """
  vocab, merges = tj['model']['vocab'], tj['model']['merges']
  next_id = max(vocab.values()) + 1
  existing = {(m[0], m[1]) for m in merges}

  def add_piece(piece):
    nonlocal next_id
    if piece not in vocab:
      vocab[piece] = next_id
      next_id += 1

  def add_merge(a, b):
    if (a, b) not in existing:
      merges.insert(0, [a, b])
      existing.add((a, b))

  # compound bases NLLB lacks as pieces (tx, tz)
  for b in ('tx', 'tz'):
    if b not in vocab:
      add_piece(b)
      add_merge(b[0], b[1])
  # series: single apostrophe first, then double (the chain respects order).
  # The ▁ merges are (▁, b') — NOT (▁b, ') — because (b,') has higher
  # priority and consumes the consonant before ▁b could form.
  for b in BASES:
    add_piece(b + "'")
    add_merge(b, "'")
    add_piece('▁' + b + "'")
    add_merge('▁', b + "'")
  for b in BASES:
    add_piece(b + "''")
    add_merge(b + "'", "'")
    add_piece('▁' + b + "''")
    add_merge('▁', b + "''")
  return tj  # no extra root keys: the tokenizers serde rejects them


def extend_pairs(tj, texts, n):
  """Wide variant: top-n frequent adjacent piece pairs as merges.

  Approximation of ONE round of BPE training on jaqaru (not iterative): the
  corpus is tokenized with the series already extended and the most frequent
  pairs that are not merges yet get added.
  """
  from tokenizers import Tokenizer
  tj = json.loads(json.dumps(tj))  # copy
  tk = Tokenizer.from_str(json.dumps(tj))
  pairs = Counter()
  for t in texts:
    for w in t.split():
      toks = tk.encode(w, add_special_tokens=False).tokens
      for a, b in pairwise(toks):
        pairs[(a, b)] += 1
  existing = {(m[0], m[1]) for m in tj['model']['merges']}
  vocab, merges = tj['model']['vocab'], tj['model']['merges']
  next_id = max(vocab.values()) + 1
  added = 0
  for (a, b), _ in pairs.most_common():
    if added >= n:
      break
    if (a, b) in existing:
      continue
    merges.insert(0, [a, b])  # front: priority over the base merges
    existing.add((a, b))
    # shortcut: if a+b already exists, add the merge (makes it reachable) but
    # NEVER reassign its id — reassigning orphans the old id and produces
    # out-of-range ids vs len(vocab) (bug found in the v0.3 Colab run).
    if (a + b) not in vocab:
      vocab[a + b] = next_id
      next_id += 1
    added += 1
  return tj


def build_tukinaaki(texts, n_pairs):
  """Tukinaaki tokenizer json: series + n_pairs frequent-pair merges.

  `texts` must be the jaqaru side of the TRAIN split only (pairs are derived
  from the corpus: no leakage into dev/test).
  """
  return extend_pairs(extend_series(tokenizer_json_base()), texts, n_pairs)


def build_tokenizer(tj, dir_out=None):
  """A tokenizers.Tokenizer from the edited json; optionally saves it."""
  from tokenizers import Tokenizer
  tk = Tokenizer.from_str(json.dumps(tj))
  if dir_out:
    d = Path(dir_out)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'tokenizer.json').write_text(json.dumps(tj), encoding='utf-8')
  return tk


def measure(tk, words, freqs):
  """Fragmentation metrics per unique word + roundtrip gate."""
  pieces, broken = {}, []
  for w in words:
    ids = tk.encode(w, add_special_tokens=False).ids
    pieces[w] = len(ids)
    if tk.decode(ids).strip() != w:
      broken.append(w)
  n = len(words)
  return {
    'fertility': sum(pieces.values()) / n,
    'frac5': sum(1 for p in pieces.values() if p >= 5) / n * 100,
    'one_piece': sum(1 for p in pieces.values() if p == 1) / n * 100,
    'corpus_tokens': sum(pieces[w] * freqs[w] for w in words),
    'roundtrip_broken': broken,
  }


def main():
  import csv
  corpus = Path(__file__).resolve().parents[2] / 'jaqaru-digital-corpus' / 'data' / 'final'
  texts = []
  for fn in ('jaqaru-digital-corpus.csv', 'jaqaru-vocabulary.csv', 'jaqaru-monolingual.csv'):
    with open(corpus / fn, encoding='utf-8') as f:
      texts += [r['jqr'] for r in csv.DictReader(f) if r['jqr'].strip()]
  words = sorted({w for t in texts for w in t.split()})
  freqs = Counter(w for t in texts for w in t.split())
  print(f'jaqaru corpus: {len(texts)} lines, {len(words)} unique words')

  base = build_tokenizer(tokenizer_json_base())
  variants = {'NLLB base': base,
             'Tukinaaki-min (series)': build_tokenizer(extend_series(tokenizer_json_base()))}
  for n in (250, 500):
    variants[f'Tukinaaki-wide (+{n} pairs)'] = build_tokenizer(build_tukinaaki(texts, n))

  print(f"\n{'variant':30s} {'+vocab':>6s} {'fert':>6s} {'%>=5p':>6s} {'%1p':>6s} "
        f"{'tokens':>9s} {'broken':>6s}")
  for name, tk in variants.items():
    m = measure(tk, words, freqs)
    extra = len(tk.get_vocab()) - len(base.get_vocab())
    print(f"{name:30s} {extra:>6d} {m['fertility']:>6.2f} {m['frac5']:>6.1f} "
          f"{m['one_piece']:>6.1f} {m['corpus_tokens']:>9d} {len(m['roundtrip_broken']):>6d}")
    if m['roundtrip_broken']:
      print(f"   BROKEN: {m['roundtrip_broken'][:3]}")

  print('\nexamples (Tukinaaki-min):')
  tk = variants['Tukinaaki-min (series)']
  for w in ("uk''ap''a", "p''ak''u", "juncx'u", "tz'iqa", "p''up''ayp''up''a"):
    print(f"  {w:20s} {' '.join(tk.encode(w, add_special_tokens=False).tokens)}")
  esp = "el zorro come sandía en la hacienda"
  a = base.encode(esp, add_special_tokens=False).ids
  b = variants['Tukinaaki-min (series)'].encode(esp, add_special_tokens=False).ids
  print(f'spanish untouched: {a == b}')


if __name__ == '__main__':
  main()

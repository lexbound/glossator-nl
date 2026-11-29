# Benchmark: Glossator, spaCy and Stanza on Dutch test sets

This folder holds the harness (`run.py`), the list of sentences left out of the "overlapping removed" subsets (`exclude_ids.txt`),
and the results of the run of 29 November 2026 (`RESULTS.md`, `results.json`). All systems get the gold tokens of the test files,
so tokenisation does not enter the scores. CPU only.

## What is measured
1. UD Dutch Alpino test and UD Dutch LassySmall test: UPOS, UFeats, Lemma, UAS and LAS, scored with the official `conll18_ud_eval.py`
   (LAS ignores label subtypes, as the script does). Test sentences that also occur in other corpora were removed from the "overlapping
   removed" subsets: Alpino 587 of 596 remain, LassySmall 1654 of 1761 remain. `RESULTS.md` also has the full sets.
2. CoNLL-2002 Dutch `ned.testb` (5195 sentences): exact-span entity F1 for PER, ORG, LOC and overall. Gold MISC is not a Glossator
   label. "Strict" counts gold MISC as O, so a PER/ORG/LOC prediction on a MISC span is an error. "Masked" ignores predictions that
   overlap a gold MISC span. spaCy labels are mapped to the four types (PERSON to PER, GPE and LOC to LOC; other labels dropped).
   Glossator's fourth label is dropped. Stanza's NER model is trained on the training part of this corpus, so its row is in-domain.
3. Speed on the Alpino test file (596 sentences, 11046 words): one CPU thread (`OMP_NUM_THREADS=1`, torch and ONNX Runtime one thread),
   model load and a 20-sentence warm-up excluded, median of 3 passes.

## Test files (fetch them yourself; they are not in this repository)
```
mkdir data && cd data
curl -LO https://raw.githubusercontent.com/UniversalDependencies/UD_Dutch-Alpino/master/nl_alpino-ud-test.conllu
curl -LO https://raw.githubusercontent.com/UniversalDependencies/UD_Dutch-LassySmall/master/nl_lassysmall-ud-test.conllu
curl -LO https://universaldependencies.org/conll18/conll18_ud_eval.py
curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/conll2002.zip && unzip -j conll2002.zip conll2002/ned.testb
```
The UD files are from the `master` branches as fetched on 8 November 2026 (annotation `ALUD2.14.0`), licence CC BY-SA 4.0. The
CoNLL-2002 data may be used for research in the context of the shared task only (its README). SHA-256 of the files used:
```
20d0f718cdc73b51dbb2744386c9d4ecb1a9df6a076efa81b4c008ace3801fc0  nl_alpino-ud-test.conllu
a52efa0878331f1d49f6350ee95f86d1f6dc8578fcf90c652ce5764d486ad4cf  nl_lassysmall-ud-test.conllu
2aa748edb82e6f9c4d82e57a4bed69ded18cfa4803122c75070335d513517488  ned.testb
1072e02af00b1a56205b5e8216d51dee9b8944a104d80744afaccc78859fcb16  conll18_ud_eval.py
```
If a later `master` differs, the Alpino and LassySmall scores will differ too. The harness copies no third-party data or code.

## Reproduce
Install `spacy` with `nl_core_news_md` and `stanza` with its Dutch models (`stanza.download("nl")`, once; the harness itself never downloads).
Per system and set (`--set alpino|lassysmall|ned`), then `score` with the same arguments, then `report`:
```
python run.py predict --system spacy --set alpino --data data --out work
python run.py predict --system stanza --set alpino --data data --out work           # default package
python run.py predict --system stanza-alpino --set alpino --data data --out work    # package alpino
python run.py predict --system glossator --raw-lemmas --binary glossator --model-dir MODEL --set alpino --data data --out work
python run.py score --system glossator --pred-name glossator-rust --set alpino --data data --out work
python run.py speed --system spacy --data data --out work
python run.py report --out work
```
`--raw-lemmas` makes the binary write lemmas with the `_` markers the UD files use (`op_nemen`); without it the lemma score is about
3 points lower on UD gold. The binary cuts input lines longer than 150 tokens into pieces; the harness joins them again (4 lines in
`ned.testb`).
Stanza batches are formed with default settings; spaCy uses `nlp.pipe` with its default batch size in "batch" mode. "Single" mode
processes one sentence per call.

## Versions and machine
spaCy 3.8.18 with `nl_core_news_md` 3.8.0; Stanza 1.15.1 with its 1.15.0 Dutch resources (default package `combined`, and `alpino`);
PyTorch 2.15.0 (Stanza); Python 3.13; ONNX Runtime 1.22.x (Glossator). AMD Ryzen 9 9950X3D, 16 cores,
Windows 11. Run on 29 November 2026; the timing runs were made with the machine otherwise idle. `spacy` `nl_core_news_lg` was not
installed and is not included.

## Results
### UD Dutch Alpino test, overlapping sentences removed: 587 sentences, 10861 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 96.74 | 96.69 | 94.97 | 92.45 | 89.68 |
| spaCy nl_core_news_md | 95.29 | 75.12 | 91.09 | 86.93 | 82.55 |
| Stanza nl, default package | 97.12 | 97.25 | 96.28 | 92.94 | 90.67 |
| Stanza nl, package alpino | 96.87 | 96.76 | 94.95 | 92.05 | 89.29 |

### UD Dutch LassySmall test, overlapping sentences removed: 1654 sentences, 28382 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 97.21 | 96.00 | 95.16 | 91.94 | 88.65 |
| spaCy nl_core_news_md | 95.25 | 75.58 | 91.23 | 87.06 | 82.33 |
| Stanza nl, default package | 97.29 | 97.47 | 96.36 | 92.97 | 90.63 |
| Stanza nl, package alpino | 96.69 | 96.44 | 94.50 | 91.47 | 88.45 |

### CoNLL-2002 Dutch ned.testb: 5195 sentences, 68875 words, gold entities {'PER': 1098, 'ORG': 882, 'LOC': 774, 'MISC': 1187}

Entity F1 (gold MISC counted as O).

| system | PER | ORG | LOC | overall |
|---|---|---|---|---|
| Glossator | 85.1 | 59.7 | 65.9 | 70.9 |
| spaCy nl_core_news_md | 76.2 | 50.7 | 71.5 | 67.1 |
| Stanza nl, default package | 93.3 | 84.4 | 92.7 | 90.3 |

Entity F1 (predictions on gold MISC ignored).

| system | PER | ORG | LOC | overall |
|---|---|---|---|---|
| Glossator | 87.2 | 66.6 | 85.2 | 80.5 |
| spaCy nl_core_news_md | 78.6 | 54.6 | 73.8 | 70.1 |
| Stanza nl, default package | 94.9 | 89.4 | 94.3 | 93.0 |

### Speed on the Alpino test file, one CPU thread, model load excluded, median of passes

| system | mode | sentences/s | words/s |
|---|---|---|---|
| Glossator | file | 774.1 | 14346 |
| spaCy nl_core_news_md | single | 247.8 | 4593 |
| spaCy nl_core_news_md | batch | 414.0 | 7672 |
| Stanza nl, default package | single | 7.9 | 147 |
| Stanza nl, default package | batch | 11.7 | 217 |
| Stanza nl, package alpino | single | 7.6 | 140 |
| Stanza nl, package alpino | batch | 10.5 | 195 |

The Glossator row is the process wall time on the file minus the start-up time measured on a one-sentence file; it includes reading the file and writing CoNLL-U. Full-set tables: `RESULTS.md`.


# Results

## UD Dutch Alpino test, overlapping sentences removed: 587 sentences, 10861 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 96.74 | 96.69 | 94.97 | 92.45 | 89.68 |
| spaCy nl_core_news_md | 95.29 | 75.12 | 91.09 | 86.93 | 82.55 |
| Stanza nl, default package | 97.12 | 97.25 | 96.28 | 92.94 | 90.67 |
| Stanza nl, package alpino | 96.87 | 96.76 | 94.95 | 92.05 | 89.29 |

## UD Dutch Alpino test, all sentences: 596 sentences, 11046 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 96.70 | 96.63 | 94.95 | 92.49 | 89.72 |
| spaCy nl_core_news_md | 95.26 | 75.08 | 91.11 | 86.79 | 82.47 |
| Stanza nl, default package | 97.08 | 97.18 | 96.26 | 92.96 | 90.73 |
| Stanza nl, package alpino | 96.87 | 96.71 | 94.91 | 92.10 | 89.37 |

## UD Dutch LassySmall test, overlapping sentences removed: 1654 sentences, 28382 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 97.21 | 96.00 | 95.16 | 91.94 | 88.65 |
| spaCy nl_core_news_md | 95.25 | 75.58 | 91.23 | 87.06 | 82.33 |
| Stanza nl, default package | 97.29 | 97.47 | 96.36 | 92.97 | 90.63 |
| Stanza nl, package alpino | 96.69 | 96.44 | 94.50 | 91.47 | 88.45 |

## UD Dutch LassySmall test, all sentences: 1761 sentences, 28995 words

| system | UPOS | UFeats | Lemma | UAS | LAS |
|---|---|---|---|---|---|
| Glossator | 97.19 | 96.03 | 95.17 | 91.87 | 88.58 |
| spaCy nl_core_news_md | 95.21 | 75.65 | 91.23 | 86.96 | 82.27 |
| Stanza nl, default package | 97.29 | 97.49 | 96.38 | 92.94 | 90.61 |
| Stanza nl, package alpino | 96.64 | 96.39 | 94.39 | 91.38 | 88.39 |

## CoNLL-2002 Dutch ned.testb: 5195 sentences, 68875 words, gold entities {'PER': 1098, 'ORG': 882, 'LOC': 774, 'MISC': 1187}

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

## Speed on the Alpino test file, one CPU thread, model load excluded, median of passes

| system | mode | sentences/s | words/s |
|---|---|---|---|
| Glossator | file | 774.1 | 14346 |
| spaCy nl_core_news_md | single | 247.8 | 4593 |
| spaCy nl_core_news_md | batch | 414.0 | 7672 |
| Stanza nl, default package | single | 7.9 | 147 |
| Stanza nl, default package | batch | 11.7 | 217 |
| Stanza nl, package alpino | single | 7.6 | 140 |
| Stanza nl, package alpino | batch | 10.5 | 195 |

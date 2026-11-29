<p align="center">
  <img src="docs/banner.png" width="100%" alt="Glossator, a Dutch language pipeline in Rust. The picture shows the dependency arcs it finds in the sentence 'De rechtbank heeft de vordering afgewezen'.">
</p>

<p align="center">
  <a href="https://huggingface.co/lexbound/glossator-nl"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/model-Hugging%20Face-3B35D4"></a>
  <img alt="Language: Dutch" src="https://img.shields.io/badge/language-Dutch-3B35D4">
  <img alt="Rust 1.88 or later" src="https://img.shields.io/badge/Rust-1.88%2B-3B35D4">
  <img alt="Runs on the CPU" src="https://img.shields.io/badge/runs%20on-CPU-3B35D4">
  <a href="https://doi.org/10.5281/zenodo.24663187"><img alt="DOI 10.5281/zenodo.24663187" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24663187-3B35D4"></a>
  <a href="#licence-and-commercial-use"><img alt="Licence: noncommercial, commercial licence available" src="https://img.shields.io/badge/licence-noncommercial-3B35D4"></a>
</p>

# Glossator: Dutch NLP in Rust

Glossator is a Dutch language pipeline in Rust, in the style of spaCy. It takes text and returns, for every word, its lemma, its
part of speech, its morphological features and its place in the dependency tree, and it marks the names of persons,
organisations and places. One model of about 90 MB does all of this on the CPU, in about 2.5 milliseconds for a sentence of
25 words.

The release note, with the method and every result, is on the Lexbound site:
<https://lexbound.ai/en/lab/research/glossator-dutch-nlp-in-rust>.

<table>
  <tr>
    <td align="center"><h3>89.7</h3>parse accuracy (LAS)<br>on UD Dutch Alpino</td>
    <td align="center"><h3>96.7</h3>part-of-speech accuracy<br>on the same test set</td>
    <td align="center"><h3>774</h3>sentences per second<br>on one CPU thread</td>
    <td align="center"><h3>90 MB</h3>one model for every step<br>and no GPU needed</td>
  </tr>
</table>

## Why Glossator

- **It parses Dutch more accurately than spaCy.** On the UD Dutch Alpino test set its parse accuracy is 89.7, against 82.6 for
  spaCy's medium Dutch model and 90.7 for Stanza.
- **It is fast on plain CPUs.** On one thread it handles about 65 times as many sentences per second as Stanza and nearly
  twice as many as spaCy.
- **It is easy to ship.** It is one Rust library and one model folder. It needs neither Python nor a GPU.
- **Its output is standard.** It writes CoNLL-U or JSON with Universal Dependencies labels, so tools that read those formats
  can use it directly.

## What it does

```mermaid
flowchart LR
    T["Dutch text"] --> S["Tokens and sentences"] --> M["Glossator model"]
    M --> L["Lemma"]
    M --> P["Part of speech and morphology"]
    M --> D["Dependency parse"]
    M --> N["Names"]
```

| Step | What you get |
|---|---|
| Tokens and sentences | Word boundaries with character and byte offsets, and sentence boundaries |
| Lemma | The dictionary form of each word (`afgewezen` gives `afwijzen`) |
| Part of speech and morphology | Universal POS tags and UD features (`VERB`, `Number=Sing\|Tense=Pres`) |
| Dependency parse | A head and a UD relation for each word (`nsubj`, `obj`, `obl`) |
| Names | Spans labelled `PER`, `ORG`, `LOC` or `ANON` |

## How the model is built

<p align="center">
  <img src="docs/architecture.png" width="100%" alt="Diagram of the Glossator model. Three inputs per word (the word itself from a table of 221,745 words, hashed pieces of the word, and its spelling) are joined and pass through two convolution layers, one BiLSTM layer and two transformer layers. Five outputs follow: part of speech, morphology, lemma, names and the dependency parse.">
</p>

Glossator is an encoder. It reads the sentence once and produces one vector per word, and five small classifiers read those
vectors. It has no decoder and generates no text.

Each word enters the model in three forms: the word itself, looked up in a table of 221,745 lower-cased words; its pieces of
three to five letters, hashed into a second table; and its spelling, the first and last eight letters, read by a small
convolution. The second and the third let the model handle a word that is not in the table. The three are joined and passed
through two convolution layers, one bidirectional LSTM layer and two transformer layers with four attention heads.

Five outputs sit on top: the part of speech (17 tags), the morphological features (136 sets), the lemma (one of 3,916 rewrite
rules), the names, and the dependency parse, where a biaffine scorer picks a head for every word and one of 42 relations.
The model has 22.6 million parameters: the two tables hold 18.4 million of them, and the network itself has 4.2 million.

## Install

Glossator needs Rust (stable, 1.88 or later) and the model folder.

```
git clone https://github.com/lexbound/glossator-nl
cd glossator-nl
cargo build --release
```

The model is on Hugging Face at <https://huggingface.co/lexbound/glossator-nl>. Access is free for noncommercial use: sign in
there, fill in the short form and accept the terms, and the files open at once. Then download the model folder and pass its
path with `--model-dir`, or set `GLOSSATOR_MODEL_DIR`. [docs/MODEL-FOLDER.md](docs/MODEL-FOLDER.md) lists its files.

The build fetches ONNX Runtime by itself. To use a copy that is already on the machine, build with
`--no-default-features --features load-dynamic` and set `ORT_DYLIB_PATH` to the library.

## Use

### Command line

The tool reads a file, or standard input when no file is given.

```
$ echo "Jan Peeters woont sinds 2019 in Gent." | glossator --model-dir glossator-nl
1	Jan	Jan	PROPN	_	_	3	nsubj	_	NER=B-PER
2	Peeters	Peeters	PROPN	_	_	1	flat	_	NER=I-PER
3	woont	wonen	VERB	_	Mood=Ind|Number=Sing|Tense=Pres|VerbForm=Fin	0	root	_	_
4	sinds	sinds	ADP	_	_	5	case	_	_
5	2019	2019	NUM	_	_	3	obl	_	_
6	in	in	ADP	_	_	7	case	_	_
7	Gent	Gent	PROPN	_	Gender=Neut|Number=Sing	3	obl	_	SpaceAfter=No|NER=B-LOC
8	.	.	PUNCT	_	_	3	punct	_	_
```

| Option | Meaning |
|---|---|
| `--model-dir DIR` | The model folder (or set `GLOSSATOR_MODEL_DIR`) |
| `--format conllu\|json` | CoNLL-U (the default), or one JSON object per sentence |
| `--pretokenized` | The input has one sentence per line, with tokens separated by spaces |
| `--raw-lemmas` | Keep the marker in lemmas of separable verbs, as the UD treebanks write them (`af_wijzen`) |
| `--threads N` | Number of CPU threads (1 by default) |

The CoNLL-U output has the ten standard columns. The columns XPOS and DEPS are empty, and the names are in the last column as
`NER=B-PER`, `NER=I-PER` and so on.

### Rust

```rust
use glossator::Glossator;

let pipeline = Glossator::load("glossator-nl")?;
let doc = pipeline.analyse("De rechtbank heeft de vordering afgewezen.")?;
for token in &doc.tokens {
    println!("{}\t{}\t{}\t{}", token.text, token.lemma, token.upos, token.deprel);
}
for entity in &doc.entities {
    println!("{}\t{}", doc.entity_text(entity), entity.label);
}
```

`analyse` takes raw text. `analyse_pretokenized` takes sentences that are already split into tokens. `cargo doc --open` shows
the full interface.

## Benchmark

Measured on 29 November 2026 on public Dutch test sets, with the same gold tokens for every system and one CPU thread.

| | Part of speech | Lemma | Parse (LAS) | Names (F1) | Sentences per second |
|---|---|---|---|---|---|
| **Glossator** | **96.7** | **95.0** | **89.7** | **70.9** | **774** |
| spaCy `nl_core_news_md` 3.8 | 95.3 | 91.1 | 82.6 | 67.1 | 414 |
| Stanza 1.15, Dutch | 97.1 | 96.3 | 90.7 | 90.3 | 12 |

<p align="center">
  <img src="docs/chart-las.png" width="49%" alt="Bar chart of dependency parse accuracy (LAS) on the UD Dutch Alpino test set: Glossator 89.68, spaCy nl_core_news_md 82.55, Stanza 90.67, on an axis from 0 to 100.">
  <img src="docs/chart-speed.png" width="49%" alt="Bar chart of sentences per second on one CPU thread on the UD Dutch Alpino test file: Glossator 774.1, spaCy nl_core_news_md 414.0, Stanza 11.7, on an axis from 0 to 800.">
</p>

Part of speech, lemma and parse are scored on the UD Dutch Alpino test set with the official CoNLL 2018 script; names on the
CoNLL-2002 Dutch test set, where Stanza's name model was trained on the training part of the same corpus. spaCy and Stanza are
timed in batch mode. [bench/](bench/README.md) has the method, the commands to repeat every row, a
second test set and the full tables.

## What to know

- Dutch only.
- A sentence longer than 150 tokens is analysed in pieces.
- `ANON` marks a placeholder that stands for an anonymised name.
- The model was trained on a mix of public and licensed Dutch text. The training data and the training code are not part of
  this repository.

## Tests

`cargo test --release` runs the unit tests. With `GLOSSATOR_MODEL_DIR` set it also loads the model and compares its output
for five sentences with the stored result in `tests/`.

## Licence and commercial use

Glossator is free for research, teaching and other noncommercial use: the code is under the
[PolyForm Noncommercial License 1.0.0](LICENSE) and the model under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

**For use in a product or a service, a commercial licence is available from Lexbound: write to hello@lexbound.ai.**

The tokenizer follows spaCy's rules for Dutch; see [THIRD-PARTY.md](THIRD-PARTY.md).

## Cite

Murre, D. (2026). *Glossator: a Dutch language pipeline in Rust* (version 0.1.0). Zenodo.
<https://doi.org/10.5281/zenodo.24663187>

```bibtex
@software{murre2026glossator,
  author    = {Murre, Donald},
  title     = {Glossator: a Dutch language pipeline in Rust},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24663187},
  url       = {https://doi.org/10.5281/zenodo.24663187}
}
```

## About Lexbound

Glossator is made by [Lexbound](https://lexbound.ai), which builds AI legal research on European and national law.

- Release note: <https://lexbound.ai/en/lab/research/glossator-dutch-nlp-in-rust>
- Model: <https://huggingface.co/lexbound/glossator-nl>
- Lexbound on [LinkedIn](https://www.linkedin.com/company/lexbound), [X](https://x.com/lexboundai),
  [Bluesky](https://bsky.app/profile/lexbound.ai) and [Hugging Face](https://huggingface.co/lexbound)

Required Notice: Copyright 2026 Lexbound (https://lexbound.ai)

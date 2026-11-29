# The model folder

`Glossator::load` takes a folder with these seven files. All must be present.

| File | What it holds |
|---|---|
| `model.onnx` | The encoder and its heads. Inputs (int64): `word [1,T]`, `sub [1,T,20]`, `chars [1,T,16]`. Outputs: scores for `upos`, `morph`, `lemma`, `ner`, `arc`, plus `rel_h` and `rel_d` for the relation scorer. |
| `rel.onnx` | The dependency relation scorer. Inputs: `rel_h`, `rel_d` and the decoded `heads`. Output: `rel`, scores per relation label for each token at its head. |
| `config.json` | Layer sizes. The crate reads `n_rels` (number of relation labels) and `d_rel` (relation vector size). |
| `vocab.json` | The character list and the label lists for UPOS, morphological feature strings and relations. It also maps each lemma class to an edit tree id. |
| `words.bin` | The word list as hashes: one 64-bit FNV-1a hash (little-endian) of each lower-cased word, in id order. The first entry is word id 2; 0 is padding and 1 is unknown. |
| `edit_trees.json` | The edit trees that turn a word form into its lemma (a prefix and suffix match with substitutions). |
| `tokenizer_nl.json` | The tokenizer rules: special cases, prefix, suffix and infix patterns, URL and token-match patterns. |
| `SHA256SUMS.txt` | Checksums of the files above (optional; not read by the crate). |

Features per token: the lower-cased word looked up in the word list by its hash; up to 20 hashed character 3-, 4- and 5-grams of
`<word>` (crc32 modulo 65535, plus one); and the first 8 and last 8 characters of the word (16 at most) as character ids.

Labels the model predicts: Universal POS tags, UD morphological feature strings, UD-style dependency relations with
subtypes, and the entity types `PER`, `ORG`, `LOC` and `ANON`.

The graphs run on the ONNX Runtime CPU provider. The crate was built against `ort` 2.0.0-rc.10, which expects ONNX Runtime 1.22.x.

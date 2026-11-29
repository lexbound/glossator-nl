//! A Dutch language pipeline in Rust: tokens, sentences, lemmas, parts of speech, morphology, dependency parse and names.
//!
//! [`Glossator`] loads a model folder (see `docs/MODEL-FOLDER.md`) and analyses raw text ([`Glossator::analyse`]) or text
//! that is already split into tokens ([`Glossator::analyse_pretokenized`]). The result is a [`Doc`].
//!
//! ```no_run
//! use glossator::Glossator;
//!
//! # fn main() -> anyhow::Result<()> {
//! let g = Glossator::load("path/to/glossator-nl")?;
//! let doc = g.analyse("Jan Peeters woont in Gent. Hij werkt bij de gemeente.")?;
//! for t in &doc.tokens {
//!     println!("{}\t{}\t{}\t{}\t{}", t.text, t.lemma, t.upos, t.head, t.deprel);
//! }
//! for e in &doc.entities {
//!     println!("{} {}", e.label, doc.entity_text(e));
//! }
//! # Ok(()) }
//! ```
//!
//! # How the pipeline works
//!
//! 1. A rule-based tokenizer splits the text into tokens.
//! 2. A rule splitter cuts the text into sentences (it knows Dutch and French abbreviations such as `art.`, `nr.`, `K.B.`).
//! 3. A neural model, run with ONNX Runtime on the CPU, tags every sentence: part of speech, morphological features, lemma,
//!    head and relation of a dependency tree, and entity spans.
//!
//! # Output conventions
//!
//! The labels follow Universal Dependencies for Dutch, with these differences:
//!
//! * [`Token::lemma`] has the underscores of compound lemmas and separable verbs removed (`aansporen`); the form the model
//!   gives, with the underscore (`aan_sporen`), is in [`Token::lemma_raw`]. Placeholders such as `COMPANY_1`, URLs and file
//!   names keep their underscores in both.
//! * Heads are absolute token indices into [`Doc::tokens`]; the root of a sentence is its own head.
//! * Relation labels are the model's own UD-style labels, including subtypes such as `nsubj:pass` or `obl:arg`.
//! * [`Token::feats`] is the UD FEATS string (`Gender=Neut|Number=Sing`) and is empty when there are none.
//! * Whitespace-only tokens (a run of spaces or a line break) get the part of speech `SPACE` and the relation `dep`, are not
//!   given to the model, and are attached to the nearest real token of their sentence. [`Doc::to_conllu`] leaves them out.
//! * Entity labels are `PER`, `ORG`, `LOC` and `ANON` (a placeholder for an anonymised name).
//! * A sentence of more than 150 tokens is cut into pieces of at most 150 (at `;`, `:` or `,` when possible); each piece is
//!   a sentence of its own in [`Doc::sentences`].

#[cfg(not(any(feature = "download-binaries", feature = "load-dynamic")))]
compile_error!(
    "enable the feature `download-binaries` (the default) or `load-dynamic` to get an ONNX Runtime"
);

mod model;
mod sentences;
mod tokenizer;

use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;

pub use anyhow::{Error, Result};
use serde::Serialize;

use model::{pieces, Model};
use tokenizer::Tokenizer;

/// One analysed token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Token {
    /// The token as written.
    pub text: String,
    /// The lemma, without the underscores of compounds and separable verbs.
    pub lemma: String,
    /// The lemma as the model gives it, with the underscores (`aan_sporen`).
    pub lemma_raw: String,
    /// Universal part of speech (`NOUN`, `VERB`, ...), or `SPACE` for a whitespace-only token.
    pub upos: String,
    /// Morphological features as a UD FEATS string (`Number=Plur`), empty for none.
    pub feats: String,
    /// Index of the head token in [`Doc::tokens`]; the root of a sentence is its own head.
    pub head: usize,
    /// Dependency relation to the head (`nsubj`, `obj`, `root`, ...).
    pub deprel: String,
    /// Start offset in characters.
    pub start: usize,
    /// End offset in characters (exclusive).
    pub end: usize,
    /// Start offset in bytes.
    pub byte_start: usize,
    /// End offset in bytes (exclusive).
    pub byte_end: usize,
    /// A single space follows the token.
    pub space_after: bool,
    /// The token is the first of a sentence.
    pub is_sent_start: bool,
}

/// A named entity: a token range with a label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Entity {
    /// Index of the first token.
    pub start: usize,
    /// Index after the last token.
    pub end: usize,
    /// `PER`, `ORG`, `LOC` or `ANON`.
    pub label: String,
}

/// The analysis of a text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Doc {
    /// All tokens, in text order.
    pub tokens: Vec<Token>,
    /// Sentences as token ranges.
    pub sentences: Vec<Range<usize>>,
    /// Entities in text order.
    pub entities: Vec<Entity>,
}

/// A sentence without its whitespace tokens, with local indices (used by the writers).
struct SentenceView<'a> {
    tokens: Vec<&'a Token>,
    /// Local 0-based head per token, `None` for the root.
    heads: Vec<Option<usize>>,
    /// Entities as local token ranges.
    entities: Vec<(usize, usize, &'a str)>,
}

impl Doc {
    /// The tokens of sentence `i`.
    pub fn sentence(&self, i: usize) -> &[Token] {
        &self.tokens[self.sentences[i].clone()]
    }

    /// The text of an entity: its tokens joined as written.
    pub fn entity_text(&self, e: &Entity) -> String {
        let toks = &self.tokens[e.start..e.end];
        let mut s = String::new();
        for (i, t) in toks.iter().enumerate() {
            s.push_str(&t.text);
            if i + 1 < toks.len() && t.space_after {
                s.push(' ');
            }
        }
        s
    }

    fn view(&self, i: usize) -> SentenceView<'_> {
        let r = self.sentences[i].clone();
        let keep: Vec<usize> = r
            .clone()
            .filter(|&k| self.tokens[k].upos != "SPACE")
            .collect();
        let local = |abs: usize| keep.iter().position(|&k| k == abs);
        let heads = keep
            .iter()
            .map(|&k| {
                if self.tokens[k].head == k {
                    None
                } else {
                    local(self.tokens[k].head)
                }
            })
            .collect();
        let entities = self
            .entities
            .iter()
            .filter(|e| e.start >= r.start && e.end <= r.end)
            .filter_map(|e| {
                let a = keep.iter().position(|&k| k >= e.start)?;
                let b = keep.iter().rposition(|&k| k < e.end)?;
                (a <= b).then_some((a, b + 1, e.label.as_str()))
            })
            .collect();
        SentenceView {
            tokens: keep.iter().map(|&k| &self.tokens[k]).collect(),
            heads,
            entities,
        }
    }

    /// The analysis as CoNLL-U: ten tab-separated columns (ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC), a blank
    /// line after each sentence. XPOS and DEPS are `_`. MISC holds `SpaceAfter=No` and the entity tag (`NER=B-PER`,
    /// `NER=I-PER`). Whitespace-only tokens are left out.
    pub fn to_conllu(&self) -> String {
        self.to_conllu_with(false)
    }

    /// As [`Doc::to_conllu`]; with `raw_lemmas` the LEMMA column holds [`Token::lemma_raw`] (compound underscores kept).
    pub fn to_conllu_with(&self, raw_lemmas: bool) -> String {
        let mut out = String::new();
        for i in 0..self.sentences.len() {
            let v = self.view(i);
            if v.tokens.is_empty() {
                continue;
            }
            for (k, t) in v.tokens.iter().enumerate() {
                let mut misc: Vec<String> = Vec::new();
                if !t.space_after {
                    misc.push("SpaceAfter=No".to_string());
                }
                if let Some(&(a, _, label)) = v.entities.iter().find(|&&(a, b, _)| a <= k && k < b)
                {
                    misc.push(format!("NER={}-{label}", if a == k { "B" } else { "I" }));
                }
                let dash = |s: &str| {
                    if s.is_empty() {
                        "_".to_string()
                    } else {
                        s.to_string()
                    }
                };
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t_\t{}\t{}\t{}\t_\t{}",
                    k + 1,
                    t.text,
                    if raw_lemmas { &t.lemma_raw } else { &t.lemma },
                    t.upos,
                    dash(&t.feats),
                    v.heads[k].map_or(0, |h| h + 1),
                    t.deprel,
                    if misc.is_empty() {
                        "_".to_string()
                    } else {
                        misc.join("|")
                    }
                );
            }
            out.push('\n');
        }
        out
    }

    /// One JSON value per sentence (whitespace-only tokens left out):
    /// `{"tokens": [{"id", "text", "lemma", "upos", "feats", "head", "deprel"}], "entities": [{"start", "end", "label", "text"}]}`.
    /// `id` and `head` are 1-based within the sentence (`head` 0 is the root); entity `start` and `end` are 0-based token
    /// positions in the sentence, `end` exclusive.
    pub fn sentences_json(&self) -> Vec<serde_json::Value> {
        self.sentences_json_with(false)
    }

    /// As [`Doc::sentences_json`]; with `raw_lemmas` the `lemma` holds [`Token::lemma_raw`].
    pub fn sentences_json_with(&self, raw_lemmas: bool) -> Vec<serde_json::Value> {
        (0..self.sentences.len())
            .filter_map(|i| {
                let v = self.view(i);
                if v.tokens.is_empty() {
                    return None;
                }
                let tokens: Vec<_> = v
                    .tokens
                    .iter()
                    .enumerate()
                    .map(|(k, t)| {
                        serde_json::json!({
                            "id": k + 1, "text": t.text, "lemma": if raw_lemmas { &t.lemma_raw } else { &t.lemma }, "upos": t.upos, "feats": t.feats,
                            "head": v.heads[k].map_or(0, |h| h + 1), "deprel": t.deprel,
                        })
                    })
                    .collect();
                let entities: Vec<_> = v
                    .entities
                    .iter()
                    .map(|&(a, b, label)| {
                        let text: String = v.tokens[a..b]
                            .iter()
                            .enumerate()
                            .map(|(j, t)| if j + 1 < b - a && t.space_after { format!("{} ", t.text) } else { t.text.clone() })
                            .collect();
                        serde_json::json!({"start": a, "end": b, "label": label, "text": text})
                    })
                    .collect();
                Some(serde_json::json!({"tokens": tokens, "entities": entities}))
            })
            .collect()
    }
}

/// The Dutch pipeline: a tokenizer, a sentence splitter and the neural model. Share it by reference: every method takes
/// `&self` and it is `Send + Sync`.
pub struct Glossator {
    tok: Tokenizer,
    model: Model,
}

/// A token before analysis.
struct Piece {
    text: String,
    start: usize,
    end: usize,
    byte_start: usize,
    byte_end: usize,
    space_after: bool,
}

impl Glossator {
    /// Load the model folder with one ONNX Runtime thread per graph.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Glossator> {
        Glossator::load_with_threads(model_dir, 1)
    }

    /// Load the model folder with `threads` intra-op threads per graph (at least 1).
    pub fn load_with_threads(model_dir: impl AsRef<Path>, threads: usize) -> Result<Glossator> {
        use anyhow::Context;
        let dir = model_dir.as_ref();
        let model =
            Model::load(dir, threads).with_context(|| format!("model folder {}", dir.display()))?;
        let tok = Tokenizer::load(dir.join("tokenizer_nl.json")).context("tokenizer_nl.json")?;
        Ok(Glossator { tok, model })
    }

    /// Analyse raw text: tokenise, split into sentences, tag and parse. Empty text gives an empty [`Doc`].
    pub fn analyse(&self, text: &str) -> Result<Doc> {
        let toks = self.tok.tokenize(text);
        let pieces: Vec<Piece> = toks
            .iter()
            .map(|t| Piece {
                text: t.text.clone(),
                start: t.start,
                end: t.end,
                byte_start: t.byte_start,
                byte_end: t.byte_end,
                space_after: t.space_after,
            })
            .collect();
        let mut starts = vec![0usize];
        for off in sentences::rule_sentence_starts(text) {
            let i = toks.partition_point(|t| t.byte_start < off);
            if i > 0 && i < toks.len() {
                starts.push(i);
            }
        }
        self.assemble(pieces, starts)
    }

    /// Analyse text that is already split into tokens, one `Vec` per sentence (a longer sentence is cut as described in the
    /// crate documentation). Token offsets refer to the sentences joined by single spaces.
    pub fn analyse_pretokenized(&self, sentences: &[Vec<String>]) -> Result<Doc> {
        let mut pieces: Vec<Piece> = Vec::new();
        let mut starts = vec![0usize];
        let (mut chars, mut bytes) = (0usize, 0usize);
        for s in sentences.iter().filter(|s| !s.is_empty()) {
            starts.push(pieces.len());
            for (k, w) in s.iter().enumerate() {
                let (n, b) = (w.chars().count(), w.len());
                pieces.push(Piece {
                    text: w.clone(),
                    start: chars,
                    end: chars + n,
                    byte_start: bytes,
                    byte_end: bytes + b,
                    space_after: k + 1 < s.len(),
                });
                chars += n + 1;
                bytes += b + 1;
            }
        }
        starts.retain(|&i| i < pieces.len());
        self.assemble(pieces, starts)
    }

    /// Run the model over the sentences that start at `starts` (token indices, sorted or not; 0 is always one).
    fn assemble(&self, toks: Vec<Piece>, mut starts: Vec<usize>) -> Result<Doc> {
        let n = toks.len();
        starts.sort_unstable();
        starts.dedup();
        let is_space = |t: &Piece| t.text.chars().all(char::is_whitespace);
        let mut upos = vec!["SPACE".to_string(); n];
        let mut feats = vec![String::new(); n];
        let mut lemma_raw: Vec<String> = toks.iter().map(|t| t.text.clone()).collect();
        let mut heads: Vec<usize> = (0..n).collect();
        let mut deprel = vec!["dep".to_string(); n];
        let mut entities: Vec<Entity> = Vec::new();
        let mut sent_starts: Vec<usize> = Vec::new();
        for (si, &a) in starts.iter().enumerate() {
            let b = starts.get(si + 1).copied().unwrap_or(n);
            let real: Vec<usize> = (a..b).filter(|&i| !is_space(&toks[i])).collect();
            sent_starts.push(a);
            let words: Vec<&str> = real.iter().map(|&i| toks[i].text.as_str()).collect();
            for (pa, pb) in pieces(&words) {
                if pa > 0 {
                    sent_starts.push(real[pa]);
                }
                let out = self.model.analyse_words(&words[pa..pb])?;
                for (k, t) in out.words.into_iter().enumerate() {
                    let i = real[pa + k];
                    upos[i] = t.upos;
                    feats[i] = t.feats;
                    lemma_raw[i] = t.lemma;
                    heads[i] = usize::try_from(t.head).map_or(i, |h| real[pa + h]);
                    deprel[i] = t.deprel;
                }
                for (s, e, label) in out.ents {
                    entities.push(Entity {
                        start: real[pa + s],
                        end: real[pa + e - 1] + 1,
                        label,
                    });
                }
            }
            // whitespace tokens attach to the nearest real token of the sentence (the previous one, else the next)
            for i in a..b {
                if is_space(&toks[i]) {
                    let h = real
                        .iter()
                        .rev()
                        .find(|&&r| r < i)
                        .or_else(|| real.iter().find(|&&r| r > i))
                        .copied();
                    heads[i] = h.unwrap_or(i);
                }
            }
        }
        sent_starts.sort_unstable();
        sent_starts.dedup();
        let mut doc = Doc {
            entities,
            ..Doc::default()
        };
        for (i, t) in toks.into_iter().enumerate() {
            doc.tokens.push(Token {
                lemma: plain_lemma(&lemma_raw[i]),
                lemma_raw: std::mem::take(&mut lemma_raw[i]),
                text: t.text,
                upos: std::mem::take(&mut upos[i]),
                feats: std::mem::take(&mut feats[i]),
                head: heads[i],
                deprel: std::mem::take(&mut deprel[i]),
                start: t.start,
                end: t.end,
                byte_start: t.byte_start,
                byte_end: t.byte_end,
                space_after: t.space_after,
                is_sent_start: sent_starts.binary_search(&i).is_ok(),
            });
        }
        doc.sentences = sent_starts
            .iter()
            .enumerate()
            .map(|(k, &s)| s..sent_starts.get(k + 1).copied().unwrap_or(n))
            .collect();
        Ok(doc)
    }
}

/// The lemma with the compound / separable-verb underscores removed (`aan_sporen` gives `aansporen`).
/// An `_` is removed only when both neighbours are letters. Unchanged: placeholders (a lemma ending in `_` plus digits:
/// `COMPANY_1`), all-uppercase placeholders, URLs and file names (any of `/ : . #`), and every other `_` (leading, trailing,
/// doubled, next to a digit, a bare `_`).
fn plain_lemma(lemma: &str) -> String {
    if !lemma.contains('_') {
        return lemma.to_string();
    }
    let alias = lemma
        .rsplit_once('_')
        .is_some_and(|(_, d)| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    if alias || lemma.contains(['/', ':', '.', '#']) || !lemma.chars().any(char::is_lowercase) {
        return lemma.to_string();
    }
    let cs: Vec<char> = lemma.chars().collect();
    let mut out = String::with_capacity(lemma.len());
    for (i, &c) in cs.iter().enumerate() {
        let boundary = c == '_'
            && i > 0
            && cs[i - 1].is_alphabetic()
            && cs.get(i + 1).is_some_and(|n| n.is_alphabetic());
        if !boundary {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_lemma_rules() {
        assert_eq!(plain_lemma("aan_sporen"), "aansporen");
        assert_eq!(plain_lemma("industrie_land"), "industrieland");
        assert_eq!(plain_lemma("COMPANY_1"), "COMPANY_1");
        assert_eq!(plain_lemma("PERSOON_A"), "PERSOON_A");
        assert_eq!(plain_lemma("www.x.nl/a_b"), "www.x.nl/a_b");
        assert_eq!(plain_lemma("_x"), "_x");
        assert_eq!(plain_lemma("a__b"), "a__b");
        assert_eq!(plain_lemma("huis"), "huis");
    }

    fn tok(text: &str, head: usize, upos: &str, space_after: bool) -> Token {
        Token {
            text: text.into(),
            lemma: text.into(),
            lemma_raw: text.into(),
            upos: upos.into(),
            feats: String::new(),
            head,
            deprel: "dep".into(),
            start: 0,
            end: 0,
            byte_start: 0,
            byte_end: 0,
            space_after,
            is_sent_start: false,
        }
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn conllu_and_json_writers() {
        let doc = Doc {
            tokens: vec![
                tok("Jan", 1, "PROPN", true),
                tok("slaapt", 1, "VERB", false),
                tok("\n", 1, "SPACE", false),
                tok(".", 1, "PUNCT", false),
            ],
            sentences: vec![0..4],
            entities: vec![Entity {
                start: 0,
                end: 1,
                label: "PER".into(),
            }],
        };
        let c = doc.to_conllu();
        let lines: Vec<&str> = c.lines().collect();
        assert_eq!(lines.len(), 4); // three tokens and the blank line; the whitespace token is left out
        assert_eq!(lines[0], "1\tJan\tJan\tPROPN\t_\t_\t2\tdep\t_\tNER=B-PER");
        assert_eq!(
            lines[1],
            "2\tslaapt\tslaapt\tVERB\t_\t_\t0\tdep\t_\tSpaceAfter=No"
        );
        assert_eq!(lines[3], "");
        let j = doc.sentences_json();
        assert_eq!(j.len(), 1);
        assert_eq!(j[0]["entities"][0]["text"], "Jan");
        assert_eq!(j[0]["tokens"].as_array().map(Vec::len), Some(3));
        assert_eq!(doc.entity_text(&doc.entities[0]), "Jan");
    }
}

//! The neural part: feature building, the two ONNX graphs and the decoders.
//!
//! The model folder holds two graphs, run with ONNX Runtime on the CPU: `model.onnx` (encoder and heads for part of speech,
//! morphology, lemma edit tree, entities and head arcs) and `rel.onnx` (the dependency relation scorer, applied to the
//! decoded heads). Around the graphs: word lookup (lower-cased, by hash), crc32-hashed 3..5-gram subwords, 16-character windows,
//! greedy heads with a single root and cycle repair, constrained BIO Viterbi, and edit-tree lemma application.
//! One call analyses one sentence.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

/// Hashed subword buckets.
pub(crate) const NSUB: u32 = 1 << 16;
/// Subword n-grams per token.
pub(crate) const KSUB: usize = 20;
/// Characters per token window.
pub(crate) const NCH: usize = 16;
/// Longest sentence run through the model in one go.
pub(crate) const MAX_SENT_TOKENS: usize = 150;
/// Files of a model folder.
pub(crate) const FILES: [&str; 7] = [
    "model.onnx",
    "rel.onnx",
    "config.json",
    "vocab.json",
    "words.bin",
    "edit_trees.json",
    "tokenizer_nl.json",
];

const NER_TAGS: [&str; 9] = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-ANON", "I-ANON",
];
const EDIT_NULL: u64 = 4_294_967_295;

#[derive(Deserialize)]
struct VocabJson {
    chars: Vec<String>,
    upos: Vec<String>,
    morph: Vec<String>,
    rels: Vec<String>,
    trees: Vec<usize>,
}

#[derive(Deserialize)]
struct ConfigJson {
    n_words: usize,
    n_rels: usize,
    d_rel: usize,
}

struct Vocab {
    w2i: HashMap<u64, i64>,
    c2i: HashMap<char, i64>,
    upos: Vec<String>,
    morph: Vec<String>,
    rels: Vec<String>,
    tree_ids: Vec<usize>,
}

impl Vocab {
    /// `word_hashes[i]` is the hash of the word with id `i + 2` (0 is padding, 1 is unknown).
    fn from_json(v: VocabJson, word_hashes: Vec<u64>) -> Vocab {
        // a repeated entry keeps its last index
        let w2i = word_hashes
            .into_iter()
            .enumerate()
            .map(|(i, h)| (h, i as i64 + 2))
            .collect();
        let c2i = v
            .chars
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| c.chars().next().map(|c| (c, i as i64 + 2)))
            .collect();
        Vocab {
            w2i,
            c2i,
            upos: v.upos,
            morph: v.morph,
            rels: v.rels,
            tree_ids: v.trees,
        }
    }
}

/// 64-bit FNV-1a: the word list is stored as these hashes of the lower-cased words.
fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Read `words.bin`: one little-endian u64 per word, in id order.
fn read_word_hashes(path: &Path) -> Result<Vec<u64>> {
    let bytes = std::fs::read(path).context("words.bin")?;
    if bytes.len() % 8 != 0 {
        bail!("words.bin has {} bytes, not a multiple of 8", bytes.len());
    }
    let (chunks, _) = bytes.as_chunks::<8>();
    Ok(chunks.iter().map(|c| u64::from_le_bytes(*c)).collect())
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 == 1 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &b in data {
        c = t[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// The whole `<word>` plus its character 3-, 4- and 5-grams, hashed; the first [`KSUB`] of them.
fn subwords(w: &str) -> Vec<i64> {
    let x: Vec<char> = std::iter::once('<')
        .chain(w.chars())
        .chain(std::iter::once('>'))
        .collect();
    let mut g: Vec<String> = vec![x.iter().collect()];
    for n in 3..=5usize {
        if n < x.len() {
            for i in 0..=(x.len() - n) {
                g.push(x[i..i + n].iter().collect());
            }
        }
    }
    g.iter()
        .take(KSUB)
        .map(|s| 1 + i64::from((crc32(s.as_bytes()) % NSUB) % (NSUB - 1)))
        .collect()
}

/// The word's characters (the first 8 and last 8 when longer than [`NCH`]) as vocabulary ids (unknown = 1).
fn chars_of(w: &str, c2i: &HashMap<char, i64>) -> Vec<i64> {
    let cs: Vec<char> = w.chars().collect();
    let win: Vec<char> = if cs.len() <= NCH {
        cs
    } else {
        cs[..NCH / 2]
            .iter()
            .chain(cs[cs.len() - NCH / 2..].iter())
            .copied()
            .collect()
    };
    win.iter()
        .map(|c| c2i.get(c).copied().unwrap_or(1))
        .collect()
}

// ------------------------------------------------------------------------------------------ edit trees

#[derive(Deserialize)]
#[serde(untagged)]
enum TreeJson {
    Match { m: (usize, usize, u64, u64) },
    Subst { s: (String, String) },
}

#[derive(Deserialize)]
struct TreesJson {
    trees: Vec<TreeJson>,
}

struct EditTrees {
    trees: Vec<TreeJson>,
}

impl EditTrees {
    fn load(path: &Path) -> Result<EditTrees> {
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let t: TreesJson = serde_json::from_reader(std::io::BufReader::new(f))
            .with_context(|| format!("parse {}", path.display()))?;
        Ok(EditTrees { trees: t.trees })
    }

    /// The lemma `form` gets from tree `tid`, or `None` when the tree does not fit the form.
    fn apply(&self, tid: usize, form: &str) -> Option<String> {
        let f: Vec<char> = form.chars().collect();
        let mut out = String::new();
        self.apply_into(tid, &f, &mut out)?;
        Some(out)
    }

    fn apply_into(&self, tid: usize, f: &[char], out: &mut String) -> Option<()> {
        match self.trees.get(tid)? {
            TreeJson::Match {
                m: (pl, sl, pt, st),
            } => {
                if pl + sl > f.len() {
                    return None;
                }
                let ss = f.len() - sl;
                if *pt != EDIT_NULL {
                    self.apply_into(usize::try_from(*pt).ok()?, &f[..*pl], out)?;
                }
                out.extend(&f[*pl..ss]);
                if *st != EDIT_NULL {
                    self.apply_into(usize::try_from(*st).ok()?, &f[ss..], out)?;
                }
                Some(())
            }
            TreeJson::Subst { s: (a, b) } => {
                if f.iter().copied().eq(a.chars()) {
                    out.push_str(b);
                    Some(())
                } else {
                    None
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ decoders

/// Greedy head per token, one root, cycle repair. `arc` is row-major `[n, n + 1]` (column 0 = root, column j = token j - 1).
/// Returns the head per token, 0-based, `-1` for the root.
fn decode_tree(arc: &[f32], n: usize) -> Vec<i64> {
    let w = n + 1;
    let mut s: Vec<f64> = arc.iter().map(|&x| f64::from(x)).collect();
    for i in 0..n {
        s[i * w + i + 1] = -1e9;
    }
    let argmax = |row: &[f64]| -> usize {
        let mut best = 0;
        for (j, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = j;
            }
        }
        best
    };
    let mut head: Vec<usize> = (0..n).map(|i| argmax(&s[i * w..(i + 1) * w])).collect();
    let mut roots: Vec<usize> = (0..n).filter(|&i| head[i] == 0).collect();
    if roots.is_empty() {
        let mut i = 0;
        for k in 0..n {
            if s[k * w] > s[i * w] {
                i = k;
            }
        }
        head[i] = 0;
        roots = vec![i];
    }
    if roots.len() > 1 {
        let mut keep = roots[0];
        for &i in &roots {
            if s[i * w] > s[keep * w] {
                keep = i;
            }
        }
        for &i in &roots {
            if i != keep {
                let mut t = s[i * w..(i + 1) * w].to_vec();
                t[0] = -1e9;
                head[i] = argmax(&t);
            }
        }
    }
    // cycle repair: nodes that do not reach the root are re-headed to a node that does, at the least score loss
    loop {
        let mut valid = vec![false; n];
        for i in 0..n {
            let mut path: Vec<usize> = Vec::new();
            let mut j = i;
            let mut ok = false;
            loop {
                if head[j] == 0 || valid[j] {
                    ok = true;
                    break;
                }
                if path.contains(&j) {
                    break;
                }
                path.push(j);
                j = head[j] - 1;
            }
            if ok {
                for &p in &path {
                    valid[p] = true;
                }
                valid[j] = true;
            }
        }
        if valid.iter().all(|&v| v) {
            break;
        }
        let bad = (0..n).find(|&i| !valid[i]).unwrap_or(0);
        let mut seen: Vec<usize> = Vec::new();
        let mut i = bad;
        while !seen.contains(&i) {
            seen.push(i);
            i = head[i] - 1;
        }
        let cyc: Vec<usize> = seen[seen.iter().position(|&x| x == i).unwrap_or(0)..].to_vec();
        let vcols: Vec<usize> = (0..n).filter(|&j| valid[j]).map(|j| j + 1).collect();
        let mut best: Option<(f64, usize, usize)> = None;
        for &k in &cyc {
            for &col in &vcols {
                let gain = s[k * w + col] - s[k * w + head[k]];
                if best.is_none_or(|b| gain > b.0) {
                    best = Some((gain, k, col));
                }
            }
        }
        match best {
            Some((_, k, col)) => head[k] = col,
            None => break, // no valid node to attach to (cannot happen with a root); avoid looping
        }
    }
    head.iter().map(|&h| h as i64 - 1).collect()
}

/// Viterbi over the 9 BIO tags (start in O/B, I-X only after B-X / I-X). `logp` is row-major `[n, 9]`.
/// Returns `(start, end, type)` spans.
#[allow(clippy::needless_range_loop)]
fn decode_bio(logp: &[f32], n: usize) -> Vec<(usize, usize, String)> {
    let k = NER_TAGS.len();
    if n == 0 {
        return Vec::new();
    }
    let ok = |a: usize, b: usize| -> bool {
        !NER_TAGS[b].starts_with("I-")
            || (NER_TAGS[a] != "O" && NER_TAGS[a][2..] == NER_TAGS[b][2..])
    };
    const NEG: f64 = -1e9;
    let mut dp: Vec<f64> = (0..k)
        .map(|t| {
            if NER_TAGS[t].starts_with("I-") {
                NEG
            } else {
                f64::from(logp[t])
            }
        })
        .collect();
    let mut bp = vec![0usize; n * k];
    for i in 1..n {
        let mut nd = vec![0f64; k];
        for b in 0..k {
            let mut best = 0;
            let mut bv = dp[0] + if ok(0, b) { 0.0 } else { NEG };
            for a in 1..k {
                let v = dp[a] + if ok(a, b) { 0.0 } else { NEG };
                if v > bv {
                    bv = v;
                    best = a;
                }
            }
            bp[i * k + b] = best;
            nd[b] = bv + f64::from(logp[i * k + b]);
        }
        dp = nd;
    }
    let mut y = vec![0usize; n];
    let mut last = 0;
    for t in 1..k {
        if dp[t] > dp[last] {
            last = t;
        }
    }
    y[n - 1] = last;
    for i in (1..n).rev() {
        y[i - 1] = bp[i * k + y[i]];
    }
    let mut out = Vec::new();
    let mut cur: Option<(usize, usize, String)> = None;
    for p in 0..=n {
        let t = if p < n { NER_TAGS[y[p]] } else { "O" };
        if !t.starts_with("I-") {
            if let Some(c) = cur.take() {
                out.push(c);
            }
        }
        if let Some(ty) = t.strip_prefix("B-") {
            cur = Some((p, p + 1, ty.to_string()));
        } else if t.starts_with("I-") {
            if let Some(c) = cur.as_mut() {
                c.1 = p + 1;
            }
        }
    }
    out
}

fn argmax_row(row: &[f32]) -> usize {
    let mut best = 0;
    for (j, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = j;
        }
    }
    best
}

fn log_softmax_rows(x: &[f32], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(k) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = row.iter().map(|&v| (v - m).exp()).sum::<f32>().ln();
        out.extend(row.iter().map(|&v| v - m - lse));
    }
    out
}

/// Split a run of words into pieces of at most [`MAX_SENT_TOKENS`]: at the last `; : ,` in the second half of the window,
/// else hard. Returns `(start, end)` index pairs.
pub(crate) fn pieces(words: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < words.len() {
        let mut e = (a + MAX_SENT_TOKENS).min(words.len());
        if e < words.len() {
            if let Some(p) = (a + MAX_SENT_TOKENS / 2..e)
                .rev()
                .find(|&p| matches!(words[p], ";" | ":" | ","))
            {
                e = p + 1;
            }
        }
        out.push((a, e));
        a = e;
    }
    out
}

// ------------------------------------------------------------------------------------------ the model

/// One analysed word of a sentence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tagged {
    pub upos: String,
    /// Morphological features (`Gender=Neut|Number=Sing`), empty for none.
    pub feats: String,
    /// The lemma as the edit tree gives it (compounds keep their `_`).
    pub lemma: String,
    /// 0-based head within the sentence, `-1` for the root.
    pub head: i64,
    pub deprel: String,
}

/// One analysed sentence: words and entity spans `(start, end, label)` over the words, end exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Analysed {
    pub words: Vec<Tagged>,
    pub ents: Vec<(usize, usize, String)>,
}

/// Raw network output for one sentence of `n` words.
struct Raw {
    upos: Vec<f32>,
    morph: Vec<f32>,
    lemma: Vec<f32>,
    ner: Vec<f32>,
    arc: Vec<f32>,
    rel_h: Vec<f32>,
    rel_d: Vec<f32>,
}

fn open(path: &Path, threads: usize) -> Result<Session> {
    Session::builder()
        .map_err(|e| anyhow!("ort builder: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| anyhow!("ort intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("ort inter threads: {e}"))?
        // idle intra-op threads sleep instead of busy-waiting
        .with_intra_op_spinning(false)
        .map_err(|e| anyhow!("ort intra-op spinning: {e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow!("ort load {}: {e}", path.display()))
}

/// Vocabulary, edit trees and the two ONNX sessions.
pub(crate) struct Model {
    vocab: Vocab,
    trees: EditTrees,
    d_rel: usize,
    n_rels: usize,
    main: Mutex<Session>,
    rel: Mutex<Session>,
}

impl Model {
    /// Load the model folder. `threads` is the intra-op thread count of each session.
    pub(crate) fn load(dir: &Path, threads: usize) -> Result<Model> {
        for f in FILES {
            if !dir.join(f).is_file() {
                bail!("model folder {} lacks {f}", dir.display());
            }
        }
        let vj: VocabJson = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(
            dir.join("vocab.json"),
        )?))
        .context("vocab.json")?;
        let cj: ConfigJson = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(
            dir.join("config.json"),
        )?))
        .context("config.json")?;
        let word_hashes = read_word_hashes(&dir.join("words.bin"))?;
        if word_hashes.len() + 2 != cj.n_words {
            bail!(
                "config.json n_words {} != words.bin entries {} + 2",
                cj.n_words,
                word_hashes.len()
            );
        }
        let vocab = Vocab::from_json(vj, word_hashes);
        if vocab.rels.len() != cj.n_rels {
            bail!(
                "config.json n_rels {} != vocab.json rels {}",
                cj.n_rels,
                vocab.rels.len()
            );
        }
        let trees = EditTrees::load(&dir.join("edit_trees.json"))?;
        Ok(Model {
            vocab,
            trees,
            d_rel: cj.d_rel,
            n_rels: cj.n_rels,
            main: Mutex::new(open(&dir.join("model.onnx"), threads)?),
            rel: Mutex::new(open(&dir.join("rel.onnx"), threads)?),
        })
    }

    fn run_main(&self, word: Vec<i64>, sub: Vec<i64>, chars: Vec<i64>, n: usize) -> Result<Raw> {
        let w = Tensor::from_array(([1usize, n], word)).map_err(|e| anyhow!("word tensor: {e}"))?;
        let s =
            Tensor::from_array(([1usize, n, KSUB], sub)).map_err(|e| anyhow!("sub tensor: {e}"))?;
        let c = Tensor::from_array(([1usize, n, NCH], chars))
            .map_err(|e| anyhow!("chars tensor: {e}"))?;
        let mut sess = self.main.lock().unwrap_or_else(|p| p.into_inner());
        let out = sess
            .run(ort::inputs!["word" => w, "sub" => s, "chars" => c])
            .map_err(|e| anyhow!("ort run: {e}"))?;
        let get = |name: &str| -> Result<Vec<f32>> {
            let v = out
                .get(name)
                .ok_or_else(|| anyhow!("model.onnx has no output {name}"))?;
            let (_, d) = v
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("output {name}: {e}"))?;
            Ok(d.to_vec())
        };
        Ok(Raw {
            upos: get("upos")?,
            morph: get("morph")?,
            lemma: get("lemma")?,
            ner: get("ner")?,
            arc: get("arc")?,
            rel_h: get("rel_h")?,
            rel_d: get("rel_d")?,
        })
    }

    fn run_rel(&self, raw: &Raw, heads_col: Vec<i64>, n: usize) -> Result<Vec<f32>> {
        let d_rel = self.d_rel;
        let h = Tensor::from_array(([1usize, n + 1, d_rel], raw.rel_h.clone()))
            .map_err(|e| anyhow!("rel_h tensor: {e}"))?;
        let d = Tensor::from_array(([1usize, n, d_rel], raw.rel_d.clone()))
            .map_err(|e| anyhow!("rel_d tensor: {e}"))?;
        let hd = Tensor::from_array(([1usize, n], heads_col))
            .map_err(|e| anyhow!("heads tensor: {e}"))?;
        let mut sess = self.rel.lock().unwrap_or_else(|p| p.into_inner());
        let out = sess
            .run(ort::inputs!["rel_h" => h, "rel_d" => d, "heads" => hd])
            .map_err(|e| anyhow!("ort run rel: {e}"))?;
        let v = out
            .get("rel")
            .ok_or_else(|| anyhow!("rel.onnx has no output rel"))?;
        let (_, data) = v
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("output rel: {e}"))?;
        Ok(data.to_vec())
    }

    fn raw(&self, words: &[&str]) -> Result<Raw> {
        let n = words.len();
        let mut word = Vec::with_capacity(n);
        let mut sub = vec![0i64; n * KSUB];
        let mut chars = vec![0i64; n * NCH];
        for (i, w) in words.iter().enumerate() {
            let key = fnv1a64(w.to_lowercase().as_bytes());
            word.push(self.vocab.w2i.get(&key).copied().unwrap_or(1));
            for (k, v) in subwords(w).into_iter().enumerate() {
                sub[i * KSUB + k] = v;
            }
            for (k, v) in chars_of(w, &self.vocab.c2i).into_iter().enumerate() {
                chars[i * NCH + k] = v;
            }
        }
        self.run_main(word, sub, chars, n)
    }

    /// Analyse one sentence of words (at most [`MAX_SENT_TOKENS`] are meant to be passed; [`pieces`] cuts longer runs).
    pub(crate) fn analyse_words(&self, words: &[&str]) -> Result<Analysed> {
        let n = words.len();
        if n == 0 {
            return Ok(Analysed {
                words: Vec::new(),
                ents: Vec::new(),
            });
        }
        let v = &self.vocab;
        let raw = self.raw(words)?;
        if raw.arc.len() != n * (n + 1)
            || raw.ner.len() != n * NER_TAGS.len()
            || raw.upos.len() != n * v.upos.len()
            || raw.morph.len() != n * v.morph.len()
            || raw.lemma.len() != n * v.tree_ids.len()
        {
            bail!("model output sizes do not match vocab.json (n = {n})");
        }
        let heads = decode_tree(&raw.arc, n);
        let hcol: Vec<i64> = heads.iter().map(|h| h + 1).collect();
        let rel = self.run_rel(&raw, hcol, n)?;
        if rel.len() != n * self.n_rels {
            bail!("rel.onnx output size {} != {}", rel.len(), n * self.n_rels);
        }
        let (ku, km, kl) = (v.upos.len(), v.morph.len(), v.tree_ids.len());
        let tagged = (0..n)
            .map(|i| {
                let tree = v.tree_ids[argmax_row(&raw.lemma[i * kl..(i + 1) * kl])];
                let lemma = match self.trees.apply(tree, words[i]) {
                    Some(l) if !l.is_empty() => l,
                    _ => words[i].to_string(),
                };
                Tagged {
                    upos: v.upos[argmax_row(&raw.upos[i * ku..(i + 1) * ku])].clone(),
                    feats: v.morph[argmax_row(&raw.morph[i * km..(i + 1) * km])].clone(),
                    lemma,
                    head: heads[i],
                    deprel: v.rels[argmax_row(&rel[i * self.n_rels..(i + 1) * self.n_rels])]
                        .clone(),
                }
            })
            .collect();
        let ents = decode_bio(&log_softmax_rows(&raw.ner, NER_TAGS.len()), n);
        Ok(Analysed {
            words: tagged,
            ents,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a64_matches_the_reference_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn crc32_matches_zlib() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn subwords_count_and_range() {
        let s = subwords("de");
        assert_eq!(s.len(), 3); // "<de>": the whole + 3-grams "<de", "de>" (no 4-gram: n < len fails)
        let s = subwords("vennootschap");
        assert_eq!(s.len(), KSUB);
        assert!(s.iter().all(|&v| (1..i64::from(NSUB)).contains(&v)));
    }

    #[test]
    fn chars_window() {
        let c2i: HashMap<char, i64> = [('a', 2), ('b', 3)].into_iter().collect();
        assert_eq!(chars_of("abz", &c2i), vec![2, 3, 1]); // unknown = 1
        let long = "a".repeat(10) + &"b".repeat(10);
        assert_eq!(chars_of(&long, &c2i), [vec![2; 8], vec![3; 8]].concat()); // first 8 and last 8
    }

    #[test]
    fn edit_tree_apply() {
        let t = EditTrees {
            trees: vec![
                TreeJson::Subst {
                    s: ("D".into(), "d".into()),
                },
                TreeJson::Match {
                    m: (1, 0, 0, EDIT_NULL),
                },
            ],
        };
        assert_eq!(t.apply(0, "D").as_deref(), Some("d"));
        assert_eq!(t.apply(0, "x"), None);
        assert_eq!(t.apply(1, "De").as_deref(), Some("de")); // prefix "D" by tree 0, then "e" copied
        assert_eq!(t.apply(1, ""), None);
    }

    #[test]
    fn tree_decoder_makes_a_tree() {
        // 3 tokens, token 0 and 1 prefer each other (a cycle), token 2 prefers the root: cycle repair keeps one root
        let n = 3;
        let mut arc = vec![0f32; n * (n + 1)];
        // columns: 0 root, 1..=3 tokens
        arc[2] = 9.0; // t0 head = token 1
        arc[4 + 1] = 9.0; // t1 head = token 0
        arc[2 * 4] = 4.0; // t2 root
        let h = decode_tree(&arc, n);
        assert_eq!(h.iter().filter(|&&x| x == -1).count(), 1);
        // every token reaches the root
        for i in 0..n {
            let (mut j, mut steps) = (i as i64, 0);
            while j != -1 && steps <= n {
                j = h[j as usize];
                steps += 1;
            }
            assert_eq!(j, -1);
        }
    }

    #[test]
    fn bio_decoder() {
        let k = NER_TAGS.len();
        let mut lp = vec![-5f32; 4 * k];
        lp[1] = -0.1; // B-PER
        lp[k + 2] = -0.1; // I-PER
        lp[2 * k] = -0.1; // O
        lp[3 * k + 4] = -0.1; // I-ORG after O: not allowed
        let spans = decode_bio(&lp, 4);
        assert_eq!(spans, vec![(0, 2, "PER".to_string())]);
    }

    #[test]
    fn long_runs_are_cut() {
        let w: Vec<&str> = (0..400)
            .map(|i| if i % 40 == 39 { "," } else { "x" })
            .collect();
        let p = pieces(&w);
        assert!(p.iter().all(|&(a, b)| b - a <= MAX_SENT_TOKENS));
        assert_eq!(p.first().map(|x| x.0), Some(0));
        assert_eq!(p.last().map(|x| x.1), Some(400));
        assert!(p.windows(2).all(|x| x[0].1 == x[1].0));
    }
}

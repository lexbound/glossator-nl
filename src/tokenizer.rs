//! A rule-based tokenizer in the style of spaCy: special cases, then prefix, suffix and infix splitting, with a URL and a
//! token-match pattern. Rules and patterns come from `tokenizer_nl.json` in the model folder ([`Tokenizer::load`]).
//!
//! `Token::start` / `Token::end` are character offsets, the byte offsets are `byte_start` / `byte_end`.
//!
//! Regex strategy: each pattern is split into its top-level alternatives and rebuilt on the `regex` crate (linear time).
//! Consecutive plain alternatives become one regex (leftmost-first); alternatives with a simple lookbehind or lookahead run
//! the core regex and check the context by hand; anything else falls back to `fancy-regex` (the URL pattern does).
//! Python-style syntax in the patterns is rewritten at load time by [`translate`].
//!
//! A fancy-regex search that hits the backtrack limit counts as "no match" and is counted ([`Tokenizer::regex_errors`]).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use regex::{Regex, RegexBuilder};
use serde::Deserialize;

/// Backtrack budget of the fancy-regex units (the default of 1M is exhausted by a 3 KB colon-heavy URL).
const BACKTRACK_LIMIT: usize = 100_000_000;

#[allow(clippy::result_large_err)]
fn fancy(p: &str) -> std::result::Result<fancy_regex::Regex, fancy_regex::Error> {
    fancy_regex::RegexBuilder::new(p)
        .backtrack_limit(BACKTRACK_LIMIT)
        .build()
}

/// One token. `start` / `end` are character offsets into the input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub start: usize,
    pub end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    /// A single space follows the token.
    pub space_after: bool,
    /// The NORM a special-case rule set (spaCy `{ORTH: " ", NORM: "  "}`); None: the lexeme's NORM.
    pub norm: Option<String>,
}

#[derive(Deserialize)]
struct PatJson {
    pattern: String,
    flags: u32,
}

#[derive(Deserialize)]
struct RuleJson {
    orth: String,
    tokens: Vec<String>,
    /// One per token (null: no NORM in the rule); absent in exports older than the NORM field.
    #[serde(default)]
    norms: Vec<Option<String>>,
}

/// One token of a special-case rule.
struct Special {
    orth: String,
    norm: Option<String>,
}

#[derive(Deserialize)]
struct TokJson {
    faster_heuristics: bool,
    prefix: Option<PatJson>,
    suffix: Option<PatJson>,
    infix: Option<PatJson>,
    token_match: Option<PatJson>,
    url_match: Option<PatJson>,
    rules: Vec<RuleJson>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Prefix,
    Suffix,
    Infix,
}

/// A fancy-regex search error (backtrack limit): counted.
fn report(errs: &AtomicU64, _e: &fancy_regex::Error) {
    errs.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------- regex translation

/// Rewrite a Python `re` pattern so the `regex` / `fancy-regex` crates accept it with the same
/// meaning. What changes: `\uXXXX` / `\UXXXXXXXX` become `\x{..}`; inside a character class a `[`
/// is escaped and the set operators `&&`, `~~`, `--` are broken up (Python treats them as
/// literals); a leading inline flag group such as `(?iu)` is removed and `flags` (Python's
/// `re.IGNORECASE` = 2, `MULTILINE` = 8, `DOTALL` = 16) are applied as `(?i)` etc.
pub fn translate(py: &str, flags: u32) -> String {
    let mut s = py;
    let mut fl = flags;
    if s.starts_with("(?") {
        if let Some(end) = s.find(')') {
            let inner = &s[2..end];
            if !inner.is_empty() && inner.chars().all(|c| "aiLmsux".contains(c)) {
                if inner.contains('i') {
                    fl |= 2;
                }
                if inner.contains('m') {
                    fl |= 8;
                }
                if inner.contains('s') {
                    fl |= 16;
                }
                s = &s[end + 1..];
            }
        }
    }
    let mut out = String::with_capacity(s.len() + 16);
    if fl & 2 != 0 {
        out.push_str("(?i)");
    }
    if fl & 8 != 0 {
        out.push_str("(?m)");
    }
    if fl & 16 != 0 {
        out.push_str("(?s)");
    }
    let ch: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut in_class = false;
    while i < ch.len() {
        let c = ch[i];
        if c == '\\' && i + 1 < ch.len() {
            let d = ch[i + 1];
            if d == 'u' || d == 'U' {
                let n = if d == 'u' { 4 } else { 8 };
                if i + 2 + n <= ch.len() {
                    let hex: String = ch[i + 2..i + 2 + n].iter().collect();
                    out.push_str(&format!("\\x{{{hex}}}"));
                    i += 2 + n;
                    continue;
                }
            }
            out.push(c);
            out.push(d);
            i += 2;
            continue;
        }
        if in_class {
            match c {
                ']' => {
                    in_class = false;
                    out.push(c);
                }
                '[' => out.push_str("\\["),
                '&' | '~' | '-' if i + 1 < ch.len() && ch[i + 1] == c => {
                    out.push(c);
                    out.push('\\');
                    out.push(c);
                    i += 2;
                    continue;
                }
                _ => out.push(c),
            }
        } else if c == '[' {
            in_class = true;
            out.push(c);
            if i + 1 < ch.len() && ch[i + 1] == '^' {
                out.push('^');
                i += 1;
            }
            if i + 1 < ch.len() && ch[i + 1] == ']' {
                out.push_str("\\]");
                i += 1;
            }
        } else {
            out.push(c);
        }
        i += 1;
    }
    out
}

fn build_regex(py: &str, flags: u32) -> Result<Regex> {
    RegexBuilder::new(&translate(py, flags))
        .size_limit(1 << 30)
        .dfa_size_limit(1 << 29)
        .build()
        .map_err(|e| anyhow!("regex build failed: {e}"))
}

/// Top-level `|` split of a Python pattern (respects groups, classes and escapes).
fn split_alts(p: &str) -> Vec<&str> {
    let b = p.as_bytes();
    let mut out = Vec::new();
    let (mut depth, mut in_class, mut start, mut i) = (0i32, false, 0usize, 0usize);
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'[' if !in_class => {
                in_class = true;
                if i + 1 < b.len() && b[i + 1] == b'^' {
                    i += 1;
                }
                if i + 1 < b.len() && b[i + 1] == b']' {
                    i += 1;
                }
            }
            b']' if in_class => in_class = false,
            b'(' if !in_class => depth += 1,
            b')' if !in_class => depth -= 1,
            b'|' if !in_class && depth == 0 => {
                out.push(&p[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&p[start..]);
    out
}

/// Index of the `)` closing the group that opens at `open`.
fn group_end(b: &[u8], open: usize) -> Option<usize> {
    let (mut depth, mut in_class, mut i) = (0i32, false, open);
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'[' if !in_class => {
                in_class = true;
                if i + 1 < b.len() && b[i + 1] == b'^' {
                    i += 1;
                }
                if i + 1 < b.len() && b[i + 1] == b']' {
                    i += 1;
                }
            }
            b']' if in_class => in_class = false,
            b'(' if !in_class => depth += 1,
            b')' if !in_class => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Start of the last top-level group of `body`, if that group ends exactly at the end of `body`.
fn last_group_start(body: &str) -> Option<usize> {
    let b = body.as_bytes();
    let (mut depth, mut in_class, mut i) = (0i32, false, 0usize);
    let mut cur = 0usize;
    let mut last: Option<(usize, usize)> = None;
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
                continue;
            }
            b'[' if !in_class => {
                in_class = true;
                if i + 1 < b.len() && b[i + 1] == b'^' {
                    i += 1;
                }
                if i + 1 < b.len() && b[i + 1] == b']' {
                    i += 1;
                }
            }
            b']' if in_class => in_class = false,
            b'(' if !in_class => {
                if depth == 0 {
                    cur = i;
                }
                depth += 1;
            }
            b')' if !in_class => {
                depth -= 1;
                if depth == 0 {
                    last = Some((cur, i));
                }
            }
            _ => {}
        }
        i += 1;
    }
    match last {
        Some((s, e)) if e + 1 == b.len() => Some(s),
        _ => None,
    }
}

/// Number of characters a lookbehind body matches, when it is a plain sequence of single-character
/// atoms (classes, escapes, literals). `None` for anything else.
fn count_atoms(x: &str) -> Option<usize> {
    let ch: Vec<char> = x.chars().collect();
    let (mut i, mut n) = (0usize, 0usize);
    while i < ch.len() {
        match ch[i] {
            '[' => {
                i += 1;
                if i < ch.len() && ch[i] == '^' {
                    i += 1;
                }
                if i < ch.len() && ch[i] == ']' {
                    i += 1;
                }
                loop {
                    if i >= ch.len() {
                        return None;
                    }
                    if ch[i] == '\\' {
                        i += 2;
                        continue;
                    }
                    if ch[i] == ']' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                n += 1;
            }
            '\\' => {
                let d = *ch.get(i + 1)?;
                match d {
                    'u' => i += 6,
                    'U' => i += 10,
                    'w' | 'd' | 's' | 'W' | 'D' | 'S' => i += 2,
                    _ if d.is_ascii_alphanumeric() => return None,
                    _ => i += 2,
                }
                n += 1;
            }
            '(' | ')' | '|' | '*' | '+' | '?' | '{' | '}' | '.' | '^' | '$' => return None,
            _ => {
                i += 1;
                n += 1;
            }
        }
    }
    Some(n)
}

// ---------------------------------------------------------------- search units

struct Look {
    neg: bool,
    /// lookbehind: number of characters to step back
    n: usize,
    re: Regex,
}

impl Look {
    fn behind_ok(&self, s: &str, p: usize) -> bool {
        let mut q = p;
        for _ in 0..self.n {
            if q == 0 {
                return self.neg;
            }
            q -= 1;
            while !s.is_char_boundary(q) {
                q -= 1;
            }
        }
        self.re.is_match(&s[q..p]) != self.neg
    }
    fn ahead_ok(&self, s: &str, p: usize) -> bool {
        self.re.is_match(&s[p..]) != self.neg
    }
}

enum Unit {
    /// plain alternatives, one regex (leftmost-first)
    Plain(Regex),
    /// core regex with hand-checked lookbehind / lookahead
    Look {
        lb: Option<Look>,
        core: Regex,
        la: Option<Look>,
    },
    /// exact fallback
    Fancy(fancy_regex::Regex),
}

fn char_width_at(s: &str, i: usize) -> usize {
    s[i..].chars().next().map_or(1, char::len_utf8)
}

impl Unit {
    /// Leftmost match starting at byte offset >= `from`. A fancy-regex error counts in `errs` and is "no match".
    fn next(&self, s: &str, from: usize, errs: &AtomicU64) -> Option<(usize, usize)> {
        if from > s.len() {
            return None;
        }
        match self {
            Unit::Plain(r) => r.find_at(s, from).map(|m| (m.start(), m.end())),
            Unit::Look { lb, core, la } => {
                let mut p = from;
                loop {
                    if p > s.len() {
                        return None;
                    }
                    let m = core.find_at(s, p)?;
                    let ok = lb.as_ref().is_none_or(|l| l.behind_ok(s, m.start()))
                        && la.as_ref().is_none_or(|l| l.ahead_ok(s, m.end()));
                    if ok {
                        return Some((m.start(), m.end()));
                    }
                    if m.start() >= s.len() {
                        return None;
                    }
                    p = m.start() + char_width_at(s, m.start());
                }
            }
            Unit::Fancy(r) => match r.find_from_pos(s, from) {
                Ok(m) => m.map(|m| (m.start(), m.end())),
                Err(e) => {
                    report(errs, &e);
                    None
                }
            },
        }
    }
}

fn has_look(alt: &str) -> bool {
    ["(?<=", "(?<!", "(?=", "(?!"]
        .iter()
        .any(|k| alt.contains(k))
}

fn build_look_unit(alt: &str, kind: Kind) -> Option<Unit> {
    let mut body = alt;
    match kind {
        Kind::Prefix => body = body.strip_prefix('^')?,
        Kind::Suffix => body = body.strip_suffix('$')?,
        Kind::Infix => {}
    }
    let mut lb = None;
    if body.starts_with("(?<=") || body.starts_with("(?<!") {
        let neg = body.as_bytes()[3] == b'!';
        let end = group_end(body.as_bytes(), 0)?;
        let x = &body[4..end];
        let n = count_atoms(x)?;
        let re = build_regex(&format!("^(?:{x})$"), 0).ok()?;
        lb = Some(Look { neg, n, re });
        body = &body[end + 1..];
    }
    let mut la = None;
    if body.ends_with(')') {
        if let Some(gs) = last_group_start(body) {
            let g = &body[gs..];
            if g.starts_with("(?=") || g.starts_with("(?!") {
                let neg = g.as_bytes()[2] == b'!';
                let z = &g[3..g.len() - 1];
                let re = build_regex(&format!("^(?:{z})"), 0).ok()?;
                la = Some(Look { neg, n: 0, re });
                body = &body[..gs];
            }
        }
    }
    if body.contains("(?<") || body.contains("(?=") || body.contains("(?!") {
        return None;
    }
    let core = match kind {
        Kind::Prefix => format!("^(?:{body})"),
        Kind::Suffix => format!("(?:{body})$"),
        Kind::Infix => format!("(?:{body})"),
    };
    let core = build_regex(&core, 0).ok()?;
    Some(Unit::Look { lb, core, la })
}

fn build_units(p: &PatJson, kind: Kind) -> Result<Vec<Unit>> {
    // the affix units are built from the bare pattern: a Python flag (IGNORECASE ...) would be lost
    if p.flags != 0 {
        bail!("tokenizer {kind:?} pattern has regex flags {}; only token_match / url_match apply flags", p.flags);
    }
    let pattern = p.pattern.as_str();
    let mut units = Vec::new();
    let mut pure: Vec<&str> = Vec::new();
    let flush = |pure: &mut Vec<&str>, units: &mut Vec<Unit>| -> Result<()> {
        if !pure.is_empty() {
            let joined = format!("(?:{})", pure.join("|"));
            units.push(Unit::Plain(build_regex(&joined, 0)?));
            pure.clear();
        }
        Ok(())
    };
    for alt in split_alts(pattern) {
        if !has_look(alt) {
            pure.push(alt);
            continue;
        }
        flush(&mut pure, &mut units)?;
        match build_look_unit(alt, kind) {
            Some(u) => units.push(u),
            None => units.push(Unit::Fancy(
                fancy(&translate(alt, 0)).map_err(|e| anyhow!("fancy regex: {e}"))?,
            )),
        }
    }
    flush(&mut pure, &mut units)?;
    Ok(units)
}

/// token_match / url_match: a whole-pattern boolean match at the start of the string.
enum Matcher {
    Re(Regex),
    Fancy {
        re: fancy_regex::Regex,
        needs_dot: bool,
    },
}

impl Matcher {
    fn build(p: &PatJson, fancy_needed: bool) -> Result<Matcher> {
        let t = translate(&p.pattern, p.flags);
        if !fancy_needed {
            if let Ok(r) = RegexBuilder::new(&t)
                .size_limit(1 << 30)
                .dfa_size_limit(1 << 29)
                .build()
            {
                return Ok(Matcher::Re(r));
            }
        }
        // spaCy's URL pattern: both host alternatives contain a literal `.`, so a string without
        // one can never match (cheap pre-filter, checked against the pattern's own head).
        let needs_dot = p.pattern.starts_with("(?u)^(?:(?:[\\w\\+\\-\\.]{2,})://)?");
        let re = fancy(&t).map_err(|e| anyhow!("fancy regex: {e}"))?;
        Ok(Matcher::Fancy { re, needs_dot })
    }
    fn is_match(&self, s: &str, errs: &AtomicU64) -> bool {
        match self {
            Matcher::Re(r) => r.is_match(s),
            Matcher::Fancy { re, needs_dot } => {
                if *needs_dot && !s.contains('.') {
                    return false;
                }
                re.is_match(s).unwrap_or_else(|e| {
                    report(errs, &e);
                    false
                })
            }
        }
    }
}

// ---------------------------------------------------------------- tokenizer

#[derive(Clone, Copy)]
struct Tok<'a> {
    bs: usize,
    be: usize,
    space: bool,
    /// a special-case rule's NORM
    norm: Option<&'a str>,
}

/// Python `str.isspace`: Unicode White_Space plus U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub struct Tokenizer {
    specials: HashMap<String, Vec<Special>>,
    prefix: Vec<Unit>,
    suffix: Vec<Unit>,
    infix: Vec<Unit>,
    token_match: Option<Matcher>,
    url_match: Option<Matcher>,
    /// special-case phrase matcher (spaCy `_special_matcher`): first token text -> pattern ids
    phrase_first: HashMap<String, Vec<usize>>,
    phrases: Vec<Vec<String>>,
    /// fancy-regex searches that hit the backtrack limit
    regex_errors: AtomicU64,
}

impl Tokenizer {
    /// Load an exported `tokenizer_<lang>.json`.
    pub fn load(path: impl AsRef<Path>) -> Result<Tokenizer> {
        let path = path.as_ref();
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &str) -> Result<Tokenizer> {
        let j: TokJson = serde_json::from_str(raw).context("parse tokenizer json")?;
        let units = |p: &Option<PatJson>, k: Kind| -> Result<Vec<Unit>> {
            match p {
                Some(p) => build_units(p, k),
                None => Ok(Vec::new()),
            }
        };
        let mut specials = HashMap::with_capacity(j.rules.len());
        for r in &j.rules {
            if !r.norms.is_empty() && r.norms.len() != r.tokens.len() {
                bail!(
                    "tokenizer rule {:?}: {} norms for {} tokens",
                    r.orth,
                    r.norms.len(),
                    r.tokens.len()
                );
            }
            if r.tokens.concat() != r.orth {
                bail!(
                    "tokenizer rule {:?}: tokens {:?} do not spell the rule",
                    r.orth,
                    r.tokens
                );
            }
            let toks = r
                .tokens
                .iter()
                .enumerate()
                .map(|(i, t)| Special {
                    orth: t.clone(),
                    norm: r.norms.get(i).cloned().flatten(),
                })
                .collect();
            specials.insert(r.orth.clone(), toks);
        }
        let mut tk = Tokenizer {
            specials,
            prefix: units(&j.prefix, Kind::Prefix)?,
            suffix: units(&j.suffix, Kind::Suffix)?,
            infix: units(&j.infix, Kind::Infix)?,
            token_match: j
                .token_match
                .as_ref()
                .map(|p| Matcher::build(p, false))
                .transpose()?,
            // url_match always uses fancy-regex: it holds negative lookaheads of several characters
            url_match: j
                .url_match
                .as_ref()
                .map(|p| Matcher::build(p, true))
                .transpose()?,
            phrase_first: HashMap::new(),
            phrases: Vec::new(),
            regex_errors: AtomicU64::new(0),
        };
        // `add_special_case`: rules that contain a space or an affix / infix are also matched on
        // the finished doc, as the token sequence of the rule string tokenized WITHOUT special cases.
        let mut keys: Vec<&String> = tk.specials.keys().collect();
        keys.sort();
        let mut phrases = Vec::new();
        for k in keys {
            if !j.faster_heuristics
                || tk.prefix_len(k) != 0
                || !tk.find_infix(k).is_empty()
                || tk.suffix_len(k) != 0
                || k.contains(' ')
            {
                let toks = tk.tokenize_raw(k, false);
                let texts: Vec<String> = toks.iter().map(|t| k[t.bs..t.be].to_string()).collect();
                if !texts.is_empty() {
                    phrases.push(texts);
                }
            }
        }
        for (i, p) in phrases.iter().enumerate() {
            tk.phrase_first.entry(p[0].clone()).or_default().push(i);
        }
        tk.phrases = phrases;
        Ok(tk)
    }

    // ---- affix finders (spaCy find_prefix / find_suffix / find_infix), lengths in bytes

    fn prefix_len(&self, s: &str) -> usize {
        for u in &self.prefix {
            if let Some((st, en)) = u.next(s, 0, &self.regex_errors) {
                if st == 0 {
                    return en;
                }
            }
        }
        0
    }

    fn suffix_len(&self, s: &str) -> usize {
        let mut best: Option<usize> = None;
        for u in &self.suffix {
            if let Some((st, _)) = u.next(s, 0, &self.regex_errors) {
                best = Some(best.map_or(st, |b| b.min(st)));
            }
        }
        best.map_or(0, |b| s.len() - b)
    }

    /// `re.finditer` over the alternation: earliest start, ties to the earliest alternative; an
    /// empty match at the position of the previous empty match is skipped.
    ///
    /// Linear: each unit's next match is cached and searched again only once `pos` has passed its
    /// start (a unit's leftmost match from `p` is also its leftmost match from any `q` in `p..=start`,
    /// and a unit with no match from `p` has none from any later `q`).
    fn find_infix(&self, s: &str) -> Vec<(usize, usize)> {
        let errs = &self.regex_errors;
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut must_advance = false;
        // per unit: None = not searched yet; Some(m) = its leftmost match from an earlier position
        let mut cache: Vec<Option<Option<(usize, usize)>>> = vec![None; self.infix.len()];
        while pos <= s.len() {
            let mut best: Option<(usize, usize)> = None;
            for (u, c) in self.infix.iter().zip(cache.iter_mut()) {
                let mut m = match *c {
                    Some(None) => None,
                    Some(Some((st, en))) if st >= pos => Some((st, en)),
                    _ => {
                        let m = u.next(s, pos, errs);
                        *c = Some(m);
                        m
                    }
                };
                if must_advance {
                    if let Some((st, en)) = m {
                        if st == pos && en == pos {
                            m = if pos < s.len() {
                                u.next(s, pos + char_width_at(s, pos), errs)
                            } else {
                                None
                            };
                            *c = Some(m);
                        }
                    }
                }
                if let Some((st, en)) = m {
                    if best.is_none_or(|(bs, _)| st < bs) {
                        best = Some((st, en));
                    }
                }
            }
            match best {
                None => break,
                Some((st, en)) => {
                    out.push((st, en));
                    must_advance = st == en;
                    pos = en;
                }
            }
        }
        out
    }

    fn token_matches(&self, s: &str) -> bool {
        self.token_match
            .as_ref()
            .is_some_and(|m| m.is_match(s, &self.regex_errors))
    }

    fn url_matches(&self, s: &str) -> bool {
        self.url_match
            .as_ref()
            .is_some_and(|m| m.is_match(s, &self.regex_errors))
    }

    // ---- tokenization

    /// spaCy `Tokenizer.__call__`: tokens of `text` (boundaries identical to `nlp.make_doc`).
    pub fn tokenize(&self, text: &str) -> Vec<Token> {
        let toks = self.tokenize_raw(text, true);
        let toks = self.apply_special_cases(text, toks);
        let mut out = Vec::with_capacity(toks.len());
        let (mut bpos, mut cpos) = (0usize, 0usize);
        for t in toks {
            cpos += text[bpos..t.bs].chars().count();
            let n = text[t.bs..t.be].chars().count();
            out.push(Token {
                start: cpos,
                end: cpos + n,
                byte_start: t.bs,
                byte_end: t.be,
                text: text[t.bs..t.be].to_string(),
                space_after: t.space,
                norm: t.norm.map(str::to_string),
            });
            cpos += n;
            bpos = t.be;
        }
        out
    }

    /// `_tokenize_affixes`: whitespace split + per-chunk affix / infix tokenization.
    fn tokenize_raw(&self, text: &str, with_special: bool) -> Vec<Tok<'_>> {
        let mut out: Vec<Tok> = Vec::new();
        let Some(first) = text.chars().next() else {
            return out;
        };
        let mut in_ws = py_isspace(first);
        let mut start = 0usize;
        for (i, uc) in text.char_indices() {
            if py_isspace(uc) != in_ws {
                if start < i {
                    self.tokenize_chunk(text, start, i, with_special, &mut out);
                }
                if uc == ' ' {
                    if let Some(l) = out.last_mut() {
                        l.space = true;
                    }
                    start = i + 1;
                } else {
                    start = i;
                }
                in_ws = !in_ws;
            }
        }
        if start < text.len() {
            self.tokenize_chunk(text, start, text.len(), with_special, &mut out);
        }
        out
    }

    fn push_special<'a>(&self, key_start: usize, rule: &'a [Special], out: &mut Vec<Tok<'a>>) {
        let mut p = key_start;
        for t in rule {
            out.push(Tok {
                bs: p,
                be: p + t.orth.len(),
                space: false,
                norm: t.norm.as_deref(),
            });
            p += t.orth.len();
        }
    }

    fn tokenize_chunk<'a>(
        &'a self,
        text: &str,
        cs: usize,
        ce: usize,
        with_special: bool,
        out: &mut Vec<Tok<'a>>,
    ) {
        let chunk = &text[cs..ce];
        if with_special {
            if let Some(rule) = self.specials.get(chunk) {
                self.push_special(cs, rule, out);
                return;
            }
        }
        // _split_affixes
        let (mut lo, mut hi) = (cs, ce);
        let mut prefixes: Vec<(usize, usize)> = Vec::new();
        let mut suffixes: Vec<(usize, usize)> = Vec::new();
        let mut last_size = 0usize;
        while hi > lo && hi - lo != last_size {
            let s = &text[lo..hi];
            if self.token_matches(s) {
                break;
            }
            if with_special && self.specials.contains_key(s) {
                break;
            }
            last_size = hi - lo;
            let pre_len = self.prefix_len(s);
            if pre_len != 0 {
                let minus_pre = &s[pre_len..];
                if !minus_pre.is_empty() && with_special && self.specials.contains_key(minus_pre) {
                    prefixes.push((lo, lo + pre_len));
                    lo += pre_len;
                    break;
                }
            }
            let suf_len = self.suffix_len(&s[pre_len..]);
            if suf_len != 0 {
                let minus_suf = &s[..s.len() - suf_len];
                if !minus_suf.is_empty() && with_special && self.specials.contains_key(minus_suf) {
                    suffixes.push((hi - suf_len, hi));
                    hi -= suf_len;
                    break;
                }
            }
            if pre_len != 0 && suf_len != 0 && pre_len + suf_len <= s.len() {
                prefixes.push((lo, lo + pre_len));
                suffixes.push((hi - suf_len, hi));
                lo += pre_len;
                hi -= suf_len;
            } else if pre_len != 0 {
                prefixes.push((lo, lo + pre_len));
                lo += pre_len;
            } else if suf_len != 0 {
                suffixes.push((hi - suf_len, hi));
                hi -= suf_len;
            }
        }
        // _attach_tokens
        for (a, b) in &prefixes {
            out.push(Tok {
                bs: *a,
                be: *b,
                space: false,
                norm: None,
            });
        }
        if lo < hi {
            let s = &text[lo..hi];
            if let Some(rule) = if with_special {
                self.specials.get(s)
            } else {
                None
            } {
                self.push_special(lo, rule, out);
            } else if self.token_matches(s) || self.url_matches(s) {
                out.push(Tok {
                    bs: lo,
                    be: hi,
                    space: false,
                    norm: None,
                });
            } else {
                let matches = self.find_infix(s);
                if matches.is_empty() {
                    out.push(Tok {
                        bs: lo,
                        be: hi,
                        space: false,
                        norm: None,
                    });
                } else {
                    let mut start = 0usize;
                    for (is, ie) in matches {
                        if is == 0 {
                            continue;
                        }
                        if is != start {
                            out.push(Tok {
                                bs: lo + start,
                                be: lo + is,
                                space: false,
                                norm: None,
                            });
                        }
                        if is != ie {
                            out.push(Tok {
                                bs: lo + is,
                                be: lo + ie,
                                space: false,
                                norm: None,
                            });
                        }
                        start = ie;
                    }
                    if start < s.len() {
                        out.push(Tok {
                            bs: lo + start,
                            be: hi,
                            space: false,
                            norm: None,
                        });
                    }
                }
            }
        }
        for (a, b) in suffixes.iter().rev() {
            out.push(Tok {
                bs: *a,
                be: *b,
                space: false,
                norm: None,
            });
        }
    }

    /// `_apply_special_cases`: PhraseMatcher over the doc, longest-first non-overlapping spans,
    /// replaced by the rule's ORTH split when the span text is exactly a rule key.
    fn apply_special_cases<'a>(&'a self, text: &str, toks: Vec<Tok<'a>>) -> Vec<Tok<'a>> {
        if self.phrases.is_empty() || toks.is_empty() {
            return toks;
        }
        let texts: Vec<&str> = toks.iter().map(|t| &text[t.bs..t.be]).collect();
        let mut matches: Vec<(usize, usize)> = Vec::new();
        for i in 0..texts.len() {
            if let Some(ids) = self.phrase_first.get(texts[i]) {
                for &id in ids {
                    let p = &self.phrases[id];
                    if i + p.len() <= texts.len() && p.iter().zip(&texts[i..]).all(|(a, b)| a == b)
                    {
                        matches.push((i, i + p.len()));
                    }
                }
            }
        }
        if matches.is_empty() {
            return toks;
        }
        // _filter_special_spans: sort by (length, later start first), walk from the end
        matches.sort_by_key(|&(s, e)| (e - s, std::cmp::Reverse(s)));
        let mut seen: HashSet<usize> = HashSet::new();
        let mut filtered: Vec<(usize, usize)> = Vec::new();
        for &(s, e) in matches.iter().rev() {
            if !seen.contains(&s) && !seen.contains(&(e - 1)) {
                filtered.push((s, e));
            }
            for k in s..e {
                seen.insert(k);
            }
        }
        filtered.sort_by_key(|&(s, _)| s);
        let by_start: HashMap<usize, usize> = filtered.iter().map(|&(s, e)| (s, e)).collect();
        let mut out: Vec<Tok> = Vec::with_capacity(toks.len() + 4);
        let mut i = 0;
        while i < toks.len() {
            if let Some(&e) = by_start.get(&i) {
                let (a, b) = (toks[i].bs, toks[e - 1].be);
                if let Some(rule) = self.specials.get(&text[a..b]) {
                    let space = toks[e - 1].space;
                    self.push_special(a, rule, &mut out);
                    if let Some(l) = out.last_mut() {
                        l.space = space;
                    }
                } else {
                    out.extend_from_slice(&toks[i..e]);
                }
                i = e;
            } else {
                out.push(toks[i]);
                i += 1;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fancy-regex error is counted, not silently "no match".
    #[test]
    fn regex_error_is_counted() {
        let re = fancy_regex::RegexBuilder::new("(?:a+)+(?=b)")
            .backtrack_limit(10)
            .build()
            .expect("build");
        let m = Matcher::Fancy {
            re: re.clone(),
            needs_dot: false,
        };
        let errs = AtomicU64::new(0);
        assert!(!m.is_match("aaaaaaaaaaaaaaaaaaaac", &errs));
        assert_eq!(errs.load(Ordering::Relaxed), 1);
        let u = Unit::Fancy(re);
        assert_eq!(u.next("aaaaaaaaaaaaaaaaaaaac", 0, &errs), None);
        assert_eq!(errs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn affix_pattern_flags_rejected() {
        let raw = r#"{"faster_heuristics": true, "prefix": {"pattern": "^a", "flags": 2}, "suffix": null, "infix": null,
                      "token_match": null, "url_match": null, "rules": []}"#;
        let e = Tokenizer::from_json(raw)
            .err()
            .expect("flags must be rejected")
            .to_string();
        assert!(e.contains("flags"), "{e}");
        let raw = r#"{"faster_heuristics": true, "prefix": null, "suffix": null, "infix": null, "token_match": null,
                      "url_match": null, "rules": [{"orth": "ab", "tokens": ["a"], "norms": [null]}]}"#;
        assert!(
            Tokenizer::from_json(raw).is_err(),
            "rule tokens that do not spell the rule"
        );
    }

    #[test]
    fn translate_python_syntax() {
        assert_eq!(
            translate(r"[\u00A6\U0001F200-\U0001F2FF]", 0),
            r"[\x{00A6}\x{0001F200}-\x{0001F2FF}]"
        );
        assert_eq!(translate("(?iu)ab", 2), "(?i)ab");
        assert_eq!(translate("[a[b&&c--d~~e]", 0), "[a\\[b&\\&c-\\-d~\\~e]");
        assert!(Regex::new(&translate("(?u)[\\w\\+\\-\\.]{2,}", 0)).is_ok());
        assert_eq!(count_atoms("°[FfCcKk]"), Some(2));
        assert_eq!(count_atoms("[0-9]"), Some(1));
        assert_eq!(count_atoms("a|b"), None);
    }

    /// A small tokenizer built from inline rules: a special case, affixes and character offsets.
    #[test]
    fn small_tokenizer() {
        let raw = r#"{"faster_heuristics": true,
            "prefix": {"pattern": "^[\\(\\[]", "flags": 0},
            "suffix": {"pattern": "[\\)\\]\\.,;]$", "flags": 0},
            "infix": {"pattern": "[/]", "flags": 0},
            "token_match": null, "url_match": null,
            "rules": [{"orth": "bijv.", "tokens": ["bijv."], "norms": [null]}]}"#;
        let tk = Tokenizer::from_json(raw).expect("load");
        let t: Vec<String> = tk
            .tokenize("Dat (bijv. dit/dat), ja.")
            .into_iter()
            .map(|t| t.text)
            .collect();
        assert_eq!(
            t,
            ["Dat", "(", "bijv.", "dit", "/", "dat", ")", ",", "ja", "."]
        );
        let t = tk.tokenize("é  b");
        assert_eq!(t.len(), 3);
        assert_eq!((t[0].start, t[0].end, t[0].byte_end), (0, 1, 2));
        assert!(t[0].space_after && !t[1].space_after);
        assert_eq!(t[1].text, " ");
    }
}

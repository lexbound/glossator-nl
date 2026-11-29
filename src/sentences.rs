//! The rule sentence splitter.
//!
//! It cuts after `. ! ?` before a capital, quote or bracket; never after an abbreviation ([`end_broken`]); never before a
//! lower-case or digit start ([`start_broken`]); every newline cuts. The abbreviation list covers Dutch and French
//! reference, title and journal abbreviations ("Art. 51", "C.I.R. 5", "Jurispr.").
use std::sync::OnceLock;

use regex::Regex;

/// Known abbreviations, lower case, without the final dot. A cut after one of them is never made. Words that also end
/// sentences ("pas", "an", "hand", "kamer", "pand", nl "al", nl "op": "op. cit." is kept by its lower-case start) are left out on purpose, and so are "etc" and "enz": a
/// capital after them starts a sentence (a lower-case or digit start is blocked by [`start_broken`] anyway).
const ABBREVIATIONS: &[&str] = &[
    // references: article, number, page, paragraph, note, see/compare, in the same place
    "art", "artt", "nr", "nrs", "no", "n°", "p", "pp", "blz", "noot", "afd", "hfdst", "hfst",
    "bijl", "inz", "resp", "incl", "excl", "vgl", "cf", "cfr", "voy", "ibid", "id", "loc", "cit",
    "ann", "chap", "sect", "ch", "sess", "pr", "simil", "ord", "obs", "rapp", "proj", "ex", "bijv",
    "bv", "ev", "evt", "ca", "gem", "pct", "pc", "min", "tel", "tél",
    // titles and forms of address
    "dr", "mr", "prof", "dhr", "mevr", "mej", "ing", "mme", "mlle", "mgr", "cie", "ste", "ltd",
    // nl statutes, parliament, journals and courts
    "gw", "bw", "sw", "rw", "ger", "parl", "st", "kam", "sen", "handl", "arr", "tfr", "fjf", "cass",
    "jurispr", "jur", "rb", "kh", "reg", "succ", "verv", "fisc", "aanschr", "circ", "com", "comm",
    "conv", "cons", "concl", "rep", "gedr", "bull", "uitv", "uitgez", "err", "cat", "pg", "ph",
    "th", "volksv", "red", "vert", "jg", "jaarg", "ed", "fr",
    // fr statutes, parliament, journals and courts
    "doc", "rev", "éd", "coll", "jt", "sén", "repr", "représ", "enreg", "enr", "chr", "exéc",
    "trib", "civ", "spp", "ar",
];

fn re_split() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r#"[.!?]+["')\]]*\s+|\n+"#).expect("split regex"))
}
/// The base abbreviations: a cut after one of them is never made, also across a line break.
fn re_abbr() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)(?:\b(?:art|artt|nr|nrs|no|bijv|bv|vgl|cf|p|pp|blz|inz|resp|ev|evt|dr|mr|prof|ca|o\.a|d\.w\.z|m\.a\.w|cass|jurispr)|C\.I\.R|W\.I\.B)\.$")
            .expect("abbr regex")
    })
}
fn re_abbr2() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)\b(?:art|artt|nr|nrs|no|§)\.?\s*$").expect("abbr2 regex"))
}
/// A dotted abbreviation with an internal dot: K.B., B.S., Parl.St., Ger.W., i.v.m., c.-à-d., p.ex., or Doc.parl. The last part
/// has at most two letters ("W.BTW." and "W.Reg." can end a sentence).
fn re_dotted() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^(?:doc\.parl|\p{L}[\p{L}\-]{0,5}(?:\.-?\p{L}[\p{L}\-]{0,5})*\.-?(?:\p{L}{1,2}|\p{L}-\p{L}))\.$").expect("dotted regex"))
}
/// The number start: "5 ...", "5. ...", "5) ...".
fn re_num_start() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\d+(?:[.,;)]|\s|$)").expect("num regex"))
}

/// The last word of `p` with its opening brackets / quotes dropped, and an elision ("l'excl.") cut to what follows it.
fn last_word(p: &str) -> &str {
    let w = p.rsplit(char::is_whitespace).next().unwrap_or("");
    let w = w.trim_start_matches(['(', '[', '{', '«', '"', '\'', '“', '‘', '„', '’']);
    match w.rfind(['\'', '’']) {
        // l'excl., d'ex.: cut to what follows; programma's is left alone
        Some(i) if w[..i].chars().count() <= 2 => w[i..].trim_start_matches(['\'', '’']),
        _ => w,
    }
}

/// The base abbreviations (a cut after one is never made, also across a line break).
fn end_broken_old(p: &str) -> bool {
    re_abbr().is_match(p) || re_abbr2().is_match(p)
}

/// Does the text `p` (a candidate sentence, ending at the cut) end in an abbreviation? (Same line only: see
/// [`rule_sentence_starts`].)
pub fn end_broken(p: &str) -> bool {
    let p = p.trim_end();
    if end_broken_old(p) {
        return true;
    }
    if !p.ends_with('.') || p.ends_with("..") {
        return false;
    }
    let w = last_word(p);
    let mut ch = w.chars();
    // a single letter: an initial ("J. Peeters", "M. Dupont") or a list letter ("a. De huurder"), but not a unit after a
    // number ("35.586 F.", the franc)
    if let (Some(c), Some('.'), None) = (ch.next(), ch.next(), ch.next()) {
        let before = p[..p.len() - w.len()]
            .trim_end()
            .rsplit(char::is_whitespace)
            .next()
            .unwrap_or("");
        let after_number = before.ends_with(|c: char| c.is_ascii_digit())
            && before
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.' || c == ',');
        return c.is_alphabetic() && !after_number;
    }
    // acronyms that mostly end a sentence ("hors T.V.A. Certes ...") although they are dotted
    if matches!(w.to_lowercase().as_str(), "t.v.a." | "b.t.w.") {
        return false;
    }
    if re_dotted().is_match(w) {
        return true;
    }
    let stem = w.trim_end_matches('.').to_lowercase();
    ABBREVIATIONS.contains(&stem.as_str())
}

/// The starts that never begin a sentence: lower case, or a number ("5 ...", "5. ...").
fn start_broken_old(p: &str) -> bool {
    p.chars().next().is_some_and(|c| c.is_lowercase()) || re_num_start().is_match(p)
}

/// Does the text `p` (the start of the next candidate sentence) start lower case or with a digit, also with letters after
/// it ("1er", "2°", "3bis")? (Same line only: see [`rule_sentence_starts`].)
pub fn start_broken(p: &str) -> bool {
    let p = p.trim_start();
    start_broken_old(p) || p.chars().next().is_some_and(|c| c.is_ascii_digit())
}

/// Byte offsets of the sentence starts of `text`: the first start is the first non-blank piece; every newline cuts.
/// Across a line break only the base abbreviations and number starts block a cut (a heading letter, a
/// "T.V.A." or "euros." at the end of a line is a real end, and "2° ..." after a blank line starts an item).
pub fn rule_sentence_starts(text: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut s = 0usize;
    for m in re_split().find_iter(text) {
        let e = m.end();
        let grp = m.as_str();
        let cut = m.start() + grp.trim_end().len();
        let a = &text[s..cut];
        let b: String = text[e..].chars().take(12).collect();
        let blocked = if grp.contains('\n') {
            end_broken_old(a.trim_end()) || start_broken_old(&b)
        } else {
            end_broken(a) || start_broken(&b)
        };
        if grp.starts_with('\n') || !blocked {
            if !text[s..e].trim().is_empty() {
                starts.push(s);
            }
            s = e;
        }
    }
    if !text[s..].trim().is_empty() {
        starts.push(s);
    }
    starts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first five characters of every sentence of `t`.
    fn heads(t: &str) -> Vec<String> {
        rule_sentence_starts(t)
            .iter()
            .map(|&a| t[a..].chars().take(5).collect())
            .collect()
    }

    #[test]
    fn basic_rule() {
        let t = "Het is zo. Artikel 5 van de wet geldt. Zie art. 5 en volgende. dat niet.";
        assert_eq!(heads(t), vec!["Het i", "Artik", "Zie a"]); // "art. 5" abbreviation and lower-case start do not cut
    }

    #[test]
    fn articles_and_numbers_do_not_cut() {
        assert_eq!(heads("Zie art. 51 van het wetboek."), vec!["Zie a"]);
        assert_eq!(
            heads("Zie Art. 19bis, § 2, 3° van de wet. Dat is zo."),
            vec!["Zie A", "Dat i"]
        );
        assert_eq!(
            heads("Zie K.B. nr. 5 van 1 mei. Dat is zo."),
            vec!["Zie K", "Dat i"]
        );
        assert_eq!(heads("Art. 1er. Le roi."), vec!["Art. ", "Le ro"]); // the digit-start rule also covers "1er"
    }

    #[test]
    fn dutch_particle_op_ends_a_sentence() {
        assert_eq!(
            heads("Hij richt een raad op. De raad zetelt."),
            vec!["Hij r", "De ra"]
        );
        assert_eq!(
            heads("Zie op. cit., p. 5. Dat is zo."),
            vec!["Zie o", "Dat i"]
        );
    }

    #[test]
    fn initials_and_titles_do_not_cut() {
        assert_eq!(
            heads("Zoals J. Peeters zegt. Dat is zo."),
            vec!["Zoals", "Dat i"]
        );
        assert_eq!(
            heads("Selon M. Dupont a dit. Il est."),
            vec!["Selon", "Il es"]
        );
        assert_eq!(heads("Zie Dhr. Janssen en Mevr. De Smet."), vec!["Zie D"]);
    }

    #[test]
    fn references_do_not_cut() {
        assert_eq!(
            heads("Zie cf. Cass. 5 mei 2020 en Parl.St. Kamer 2010. Dat is zo."),
            vec!["Zie c", "Dat i"]
        );
        assert_eq!(
            heads("Voy. Doc. Parl. Sénat 2010. Il est."),
            vec!["Voy. ", "Il es"]
        );
        assert_eq!(heads("Soit c.-à-d. Le cas. Oui."), vec!["Soit ", "Oui."]);
        assert_eq!(
            heads("Zie i.v.m. Ger.W. artikel 5 en m.b.t. de wet. Dat is zo."),
            vec!["Zie i", "Dat i"]
        );
        assert_eq!(
            heads("Voir p. ex. Le Code. Il est."),
            vec!["Voir ", "Il es"]
        );
        assert_eq!(
            heads("Zie Denys e.a. Het Hof. Dat is zo."),
            vec!["Zie D", "Dat i"]
        );
    }

    #[test]
    fn real_sentence_ends_still_cut() {
        assert_eq!(heads("Het is zo. De wet geldt."), vec!["Het i", "De we"]);
        assert_eq!(heads("Dit, enz. De rest volgt."), vec!["Dit, ", "De re"]);
        assert_eq!(
            heads("Les impôts, etc. Le reste suit."),
            vec!["Les i", "Le re"]
        );
        assert_eq!(heads("Het gebeurt al. Dat is zo."), vec!["Het g", "Dat i"]);
        assert_eq!(heads("Ne pas. Il est."), vec!["Ne pa", "Il es"]);
        assert_eq!(
            heads("Voor 42.224 oude BEF. Alleen dat bedrag."),
            vec!["Voor ", "Allee"]
        );
        assert_eq!(
            heads("De programma's. Immers is dat zo."),
            vec!["De pr", "Immer"]
        );
        assert_eq!(
            heads("Zie artikel 4, W.BTW. Bijgevolg is het zo."),
            vec!["Zie a", "Bijge"]
        );
        assert_eq!(
            heads("Exemption de la T.V.A.\n\nArticle 5"),
            vec!["Exemp", "Artic"]
        ); // across a line break
        assert_eq!(
            heads("Maximum 100.000 euros.\n\n2° die onder"),
            vec!["Maxim", "2° di"]
        );
        assert_eq!(heads("Zie c.-à-d. Le cas."), vec!["Zie c"]);
        assert_eq!(
            heads("Voor 35.586 F. Het overschot."),
            vec!["Voor ", "Het o"]
        );
        assert_eq!(
            heads("Hors T.V.A. Certes le montant."),
            vec!["Hors ", "Certe"]
        );
        assert_eq!(heads("Zie 2018, M. Dupont."), vec!["Zie 2"]);
        assert_eq!(
            heads("Wat is dit? Het is een wet! Dat is zo."),
            vec!["Wat i", "Het i", "Dat i"]
        );
    }

    #[test]
    fn newlines_and_french_al() {
        assert_eq!(heads("Eerste regel\nTweede regel"), vec!["Eerst", "Tweed"]);
        assert_eq!(
            heads("L'art. 5, al. 2 du code. Il est."),
            vec!["L'art", "Il es"]
        );
        assert_eq!(
            heads("L'art. 5, al. 1er, CIR. Il est."),
            vec!["L'art", "Il es"]
        );
        assert_eq!(heads("Bijlage a. De huurder betaalt."), vec!["Bijla"]);
        assert_eq!(heads("   \n  "), Vec::<String>::new());
    }
}

//! Latency per sentence on the CPU with one ONNX Runtime thread.
//!
//! ```text
//! GLOSSATOR_MODEL_DIR=path/to/glossator-nl cargo run --release --example bench [-- <model_dir>]
//! ```
//!
//! For sentences of 25 and 60 tokens it prints the median over 20 different windows of the text below, 15 runs each, after a
//! warm-up. Two numbers: `analyse_pretokenized` (features, both graphs, decoders) and `analyse` on the same words joined with
//! spaces (tokenizer, sentence splitter, graphs, decoders).
use std::time::Instant;

use glossator::Glossator;

const TEXT: &str = "De gemeente organiseert elk voorjaar een markt op het plein voor de kerk, waar bewoners hun spullen kunnen verkopen. \
Wie een kraam wil huren, meldt zich minstens twee weken vooraf aan bij het onthaal van het stadhuis. \
Het weerbericht voorspelt voor zaterdag droog weer met een matige wind uit het zuidwesten, maar op zondag kan het regenen. \
Mevrouw Vermeulen heeft haar oude fiets die jarenlang in de schuur stond laten nakijken door de fietsenmaker uit de buurt. \
Tijdens de zomermaanden sluit de bibliotheek een uur eerder, zodat het personeel de boeken rustig kan terugzetten in de rekken. \
De leerlingen van de derde klas bezoeken volgende week een boerderij waar ze leren hoe kaas wordt gemaakt van verse melk. \
Als je met de trein naar het werk gaat, moet je op tijd vertrekken omdat de overstap in het station vaak langer duurt dan verwacht. \
Mijn buurman plant elk najaar nieuwe bollen in zijn tuin, zodat het in het voorjaar vol bloemen staat langs het pad naar de voordeur.";

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Split on whitespace and cut a trailing comma or full stop off a word; the full stops are dropped so that a window is one sentence.
fn words() -> Vec<String> {
    let mut out = Vec::new();
    for w in TEXT.split_whitespace() {
        if let Some(stem) = w.strip_suffix(',') {
            out.push(stem.to_string());
            out.push(",".to_string());
        } else if let Some(stem) = w.strip_suffix('.') {
            out.push(stem.to_string());
        } else {
            out.push(w.to_string());
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("GLOSSATOR_MODEL_DIR").ok())
        .ok_or_else(|| anyhow::anyhow!("pass the model folder or set GLOSSATOR_MODEL_DIR"))?;
    let g = Glossator::load(&dir)?;
    let words = words();
    println!("{} words of text, model folder {dir}", words.len());
    for n in [25usize, 60] {
        let windows: Vec<Vec<String>> = (0..20)
            .map(|k| words[k * 7 % (words.len() - n)..][..n].to_vec())
            .collect();
        let texts: Vec<String> = windows.iter().map(|w| w.join(" ")).collect();
        let sentences: Vec<[Vec<String>; 1]> = windows.iter().map(|w| [w.clone()]).collect();
        for _ in 0..2 {
            for (s, t) in sentences.iter().zip(&texts) {
                g.analyse_pretokenized(s)?;
                g.analyse(t)?;
            }
        }
        let (mut pre, mut raw) = (vec![], vec![]);
        for _ in 0..15 {
            for (s, t) in sentences.iter().zip(&texts) {
                let t0 = Instant::now();
                g.analyse_pretokenized(s)?;
                pre.push(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = Instant::now();
                g.analyse(t)?;
                raw.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!("{n} tokens: analyse_pretokenized {:.2} ms | analyse (raw text) {:.2} ms  (median of {})", median(&mut pre), median(&mut raw), pre.len());
    }
    Ok(())
}

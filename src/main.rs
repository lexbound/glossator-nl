//! Command line: analyse Dutch text from a file or standard input and print CoNLL-U or JSON.

use std::io::{Read, Write};
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use glossator::Glossator;

const USAGE: &str = "\
Usage: glossator --model-dir <dir> [--format conllu|json] [--pretokenized] [--raw-lemmas] [--threads N] [FILE]

Analyses Dutch text and prints one analysis per sentence. Reads standard input when no FILE is given.

Options:
  --model-dir <dir>  The model folder (default: the environment variable GLOSSATOR_MODEL_DIR)
  --format <f>       conllu (default): ten CoNLL-U columns, a blank line after each sentence,
                     entities as NER=B-PER / NER=I-PER in the last column
                     json: one JSON object per sentence, one per line
  --pretokenized     One sentence per line, tokens separated by single spaces (default: the whole input is raw text)
  --raw-lemmas      Keep the underscore of compound lemmas (aan_sporen) instead of the plain lemma (aansporen)
  --threads <N>      ONNX Runtime intra-op threads (default 1)
  -h, --help         This text";

struct Args {
    model_dir: String,
    json: bool,
    pretokenized: bool,
    raw_lemmas: bool,
    threads: usize,
    file: Option<String>,
}

fn parse_args() -> Result<Option<Args>> {
    let mut it = std::env::args().skip(1);
    let mut model_dir = std::env::var("GLOSSATOR_MODEL_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let (mut json, mut pretokenized, mut raw_lemmas, mut threads, mut file) =
        (false, false, false, 1usize, None);
    while let Some(a) = it.next() {
        match a.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model-dir" => model_dir = Some(it.next().context("--model-dir needs a value")?),
            "--format" => match it.next().context("--format needs a value")?.as_str() {
                "conllu" => json = false,
                "json" => json = true,
                other => bail!("unknown format {other:?} (conllu or json)"),
            },
            "--pretokenized" => pretokenized = true,
            "--raw-lemmas" => raw_lemmas = true,
            "--threads" => {
                threads = it
                    .next()
                    .context("--threads needs a value")?
                    .parse()
                    .context("--threads needs a whole number")?
            }
            s if s.starts_with("--") => bail!("unknown option {s}"),
            _ => {
                if file.replace(a).is_some() {
                    bail!("only one input file is accepted");
                }
            }
        }
    }
    let model_dir =
        model_dir.context("no model folder: pass --model-dir or set GLOSSATOR_MODEL_DIR")?;
    Ok(Some(Args {
        model_dir,
        json,
        pretokenized,
        raw_lemmas,
        threads,
        file,
    }))
}

fn run(args: Args) -> Result<()> {
    let mut input = String::new();
    match &args.file {
        Some(p) => input = std::fs::read_to_string(p).with_context(|| format!("read {p}"))?,
        None => {
            std::io::stdin()
                .read_to_string(&mut input)
                .context("read standard input")?;
        }
    }
    let input = input.strip_prefix('\u{feff}').unwrap_or(&input);
    let g = Glossator::load_with_threads(&args.model_dir, args.threads)?;
    let doc = if args.pretokenized {
        let sentences: Vec<Vec<String>> = input
            .lines()
            .map(|l| {
                l.split(' ')
                    .filter(|w| !w.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .filter(|s| !s.is_empty())
            .collect();
        g.analyse_pretokenized(&sentences)?
    } else {
        g.analyse(input)?
    };
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    if args.json {
        for s in doc.sentences_json_with(args.raw_lemmas) {
            writeln!(out, "{s}")?;
        }
    } else {
        write!(out, "{}", doc.to_conllu_with(args.raw_lemmas))?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match parse_args() {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("glossator: {e:#}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("glossator: {e:#}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

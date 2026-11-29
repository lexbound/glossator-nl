//! Loads the model folder named by `GLOSSATOR_MODEL_DIR` and compares the analysis of five everyday sentences with a stored
//! snapshot (`tests/snapshot.conllu`). Without the variable the tests are skipped.
//!
//! To rewrite the snapshot after a deliberate change: `GLOSSATOR_UPDATE_SNAPSHOT=1 cargo test --release --test snapshot`.

use glossator::Glossator;

const TEXT: &str = "Maria Janssens woont sinds vorig jaar in Antwerpen. \
De bakker opent elke ochtend om zes uur zijn winkel. \
Volgens het weerbericht wordt het morgen droog en zonnig. \
Kinderen die in de zomer naar zee gaan, nemen vaak een emmer en een schep mee. \
Zij heeft de brief gisteren in de keuken op tafel gelegd.";

fn load() -> Option<Glossator> {
    let Some(dir) = std::env::var_os("GLOSSATOR_MODEL_DIR").filter(|d| !d.is_empty()) else {
        eprintln!("SKIPPED: GLOSSATOR_MODEL_DIR is not set (point it at the model folder to run this test)");
        return None;
    };
    Some(Glossator::load(dir).expect("load the model folder"))
}

#[test]
fn snapshot_of_five_sentences() {
    let Some(g) = load() else { return };
    let doc = g.analyse(TEXT).expect("analyse");
    assert_eq!(doc.sentences.len(), 5);
    let got = doc.to_conllu();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshot.conllu");
    if std::env::var_os("GLOSSATOR_UPDATE_SNAPSHOT").is_some() {
        std::fs::write(&path, &got).expect("write snapshot");
        eprintln!("snapshot written to {}", path.display());
        return;
    }
    let want = std::fs::read_to_string(&path).expect("read tests/snapshot.conllu");
    assert_eq!(
        got.replace("\r\n", "\n"),
        want.replace("\r\n", "\n"),
        "the analysis differs from tests/snapshot.conllu"
    );
}

#[test]
fn names_are_found() {
    let Some(g) = load() else { return };
    let doc = g.analyse(TEXT).expect("analyse");
    let found: Vec<(String, &str)> = doc
        .entities
        .iter()
        .map(|e| (doc.entity_text(e), e.label.as_str()))
        .collect();
    assert!(
        found.contains(&("Maria Janssens".to_string(), "PER")),
        "{found:?}"
    );
    assert!(
        found.contains(&("Antwerpen".to_string(), "LOC")),
        "{found:?}"
    );
}

/// The same tokens given as sentences of words give the same analysis as raw text.
#[test]
fn pretokenized_matches_raw() {
    let Some(g) = load() else { return };
    let raw = g.analyse(TEXT).expect("analyse");
    let sentences: Vec<Vec<String>> = raw
        .sentences
        .iter()
        .map(|r| {
            raw.tokens[r.clone()]
                .iter()
                .map(|t| t.text.clone())
                .collect()
        })
        .collect();
    let pre = g
        .analyse_pretokenized(&sentences)
        .expect("analyse_pretokenized");
    let key = |d: &glossator::Doc| -> Vec<(String, String, String, String, usize, String)> {
        d.tokens
            .iter()
            .map(|t| {
                (
                    t.text.clone(),
                    t.lemma.clone(),
                    t.upos.clone(),
                    t.feats.clone(),
                    t.head,
                    t.deprel.clone(),
                )
            })
            .collect()
    };
    assert_eq!(key(&pre), key(&raw));
    assert_eq!(pre.entities, raw.entities);
    assert_eq!(pre.sentences, raw.sentences);
}

#[test]
fn structure_is_consistent() {
    let Some(g) = load() else { return };
    let doc = g.analyse(TEXT).expect("analyse");
    let n = doc.tokens.len();
    for r in &doc.sentences {
        let roots = r.clone().filter(|&i| doc.tokens[i].head == i).count();
        assert_eq!(roots, 1, "one root per sentence");
        assert!(
            r.clone().all(|i| r.contains(&doc.tokens[i].head)),
            "heads stay inside the sentence"
        );
        assert!(doc.tokens[r.start].is_sent_start);
    }
    assert!(doc.entities.iter().all(|e| e.start < e.end && e.end <= n));
    assert!(g.analyse("").expect("empty").tokens.is_empty());
}

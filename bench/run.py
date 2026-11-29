#!/usr/bin/env python3
"""Benchmark harness: Glossator, spaCy and Stanza on public Dutch test sets, gold tokens.

Sub-commands (run `python run.py <cmd> -h` for options):
  predict  run one system on one test set and write its predictions
  score    score predictions (UD sets: official conll18_ud_eval.py; CoNLL-2002: exact-span entity F1)
  speed    time one system on the Alpino test file (1 CPU thread, model load excluded, median of passes)
  report   collect results/*.json and speed/*.json into RESULTS.md and results.json

Systems: glossator, spacy, stanza, stanza-alpino.
Sets:    alpino, lassysmall (UD Dutch test files), ned (CoNLL-2002 Dutch ned.testb).
The data directory holds nl_alpino-ud-test.conllu, nl_lassysmall-ud-test.conllu, ned.testb and
conll18_ud_eval.py (see README.md for where to fetch them).
"""
import argparse
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"alpino": "nl_alpino-ud-test.conllu", "lassysmall": "nl_lassysmall-ud-test.conllu", "ned": "ned.testb"}
SYSTEMS = ("glossator", "spacy", "stanza", "stanza-alpino")


# ------------------------------------------------------------------ reading and writing
def read_conllu(path):
    """Sentences as {id, text, words:[{id, form, lemma, upos, xpos, feats, head, deprel, misc}]}.
    Multiword ranges and empty nodes are skipped."""
    sents, cur = [], None
    for line in open(path, encoding="utf8"):
        line = line.rstrip("\n")
        if not line.strip():
            if cur and cur["words"]:
                sents.append(cur)
            cur = None
            continue
        if cur is None:
            cur = {"id": None, "text": None, "words": []}
        if line.startswith("#"):
            m = re.match(r"# sent_id = (.*)", line)
            if m:
                cur["id"] = m.group(1)
            m = re.match(r"# text = (.*)", line)
            if m:
                cur["text"] = m.group(1)
            continue
        c = line.split("\t")
        if "." in c[0] or "-" in c[0]:
            continue
        cur["words"].append(dict(id=int(c[0]), form=c[1], lemma=c[2], upos=c[3], xpos=c[4], feats=c[5],
                                 head=int(c[6]), deprel=c[7], misc=c[9] if len(c) > 9 else "_"))
    if cur and cur["words"]:
        sents.append(cur)
    return sents


def write_conllu(path, sents):
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for s in sents:
            f.write(f"# sent_id = {s['id']}\n")
            for w in s["words"]:
                f.write("\t".join(str(x) for x in (w["id"], w["form"], w["lemma"] or "_", w["upos"] or "_", w.get("xpos") or "_",
                                                   w["feats"] or "_", w["head"], w["deprel"] or "_", "_", w.get("misc") or "_")) + "\n")
            f.write("\n")


def read_conll02(path):
    """ned.testb: 'word POS tag' per line, blank line between sentences, -DOCSTART- lines skipped."""
    sents, cur = [], None
    for line in open(path, encoding="utf8"):
        line = line.rstrip("\n")
        if line.startswith("-DOCSTART-"):
            continue
        if not line.strip():
            if cur and cur["forms"]:
                sents.append(cur)
            cur = None
            continue
        p = line.split(" ")
        if cur is None:
            cur = {"forms": [], "tags": []}
        cur["forms"].append(p[0])
        cur["tags"].append(p[-1])
    if cur and cur["forms"]:
        sents.append(cur)
    for i, s in enumerate(sents):
        s["id"] = f"ned.testb.{i}"
    return sents


def load_set(data, name):
    """-> list of {id, forms, ...} for any set."""
    path = os.path.join(data, FILES[name])
    if name == "ned":
        return read_conll02(path)
    ss = read_conllu(path)
    for s in ss:
        s["forms"] = [w["form"] for w in s["words"]]
    return ss


def spans_from_bio(tags):
    out, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if cur and not (t.startswith("I-") and t[2:] == cur[2]):
            out.append(tuple(cur))
            cur = None
        if t.startswith("B-") or (t.startswith("I-") and cur is None):
            cur = [i, i + 1, t[2:]]
        elif t.startswith("I-"):
            cur[1] = i + 1
    return out


def read_exclusions():
    ex = {}
    with open(os.path.join(HERE, "exclude_ids.txt"), encoding="utf8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith("#"):
                name, sid = line.split("\t", 1)
                ex.setdefault(name, set()).add(sid)
    return ex


# ------------------------------------------------------------------ systems
def fix_roots(ws):
    """The official script wants one root per sentence. When a parser splits a gold sentence in several,
    the first root stays and each further root is attached to it with the label 'dep'."""
    roots = [w["id"] for w in ws if w["head"] == 0]
    for r in roots[1:]:
        ws[r - 1]["head"], ws[r - 1]["deprel"] = roots[0], "dep"


class Spacy:
    def __init__(self, model):
        import spacy
        self.nlp = spacy.load(model)
        self.version = f"spaCy {spacy.__version__}, {model} {self.nlp.meta['version']}"

    def docs(self, forms):
        from spacy.tokens import Doc
        return Doc(self.nlp.vocab, words=forms)

    def run_single(self, sents):
        out = []
        for s in sents:
            doc = self.docs(s["forms"])
            for _, proc in self.nlp.pipeline:
                doc = proc(doc)
            out.append(doc)
        return out

    def run_batch(self, sents):
        return list(self.nlp.pipe([self.docs(s["forms"]) for s in sents]))

    def to_ud(self, sents, docs):
        res = []
        for s, doc in zip(sents, docs):
            ws = [{"id": i + 1, "form": t.text, "lemma": t.lemma_ or "_", "upos": t.pos_ or "_", "xpos": t.tag_ or "_",
                   "feats": str(t.morph) or "_", "head": 0 if t.dep_ == "ROOT" else t.head.i + 1,
                   "deprel": "root" if t.dep_ == "ROOT" else t.dep_} for i, t in enumerate(doc)]
            fix_roots(ws)
            res.append({"id": s["id"], "words": ws})
        return res

    # OntoNotes-style labels of the spaCy model, mapped to the four CoNLL-2002 types; other labels are dropped
    LABELS = {"PERSON": "PER", "ORG": "ORG", "GPE": "LOC", "LOC": "LOC", "NORP": "MISC", "EVENT": "MISC",
              "WORK_OF_ART": "MISC", "LAW": "MISC", "LANGUAGE": "MISC", "PRODUCT": "MISC"}

    def to_ents(self, sents, docs):
        return [{"id": s["id"], "ents": [[e.start, e.end, self.LABELS[e.label_]] for e in d.ents if e.label_ in self.LABELS]}
                for s, d in zip(sents, docs)]


class Stanza:
    def __init__(self, package, ner):
        import stanza
        import torch
        torch.set_num_threads(1)
        kw = dict(lang="nl", tokenize_pretokenized=True, use_gpu=False, logging_level="WARN", download_method=None)   # models must already be in the local cache
        if ner:
            self.nlp = stanza.Pipeline(processors="tokenize,ner", **kw)
        elif package:
            self.nlp = stanza.Pipeline(processors="tokenize,pos,lemma,depparse", package=package, **kw)
        else:
            self.nlp = stanza.Pipeline(processors="tokenize,pos,lemma,depparse", **kw)
        import importlib.metadata as md
        self.version = f"Stanza {md.version('stanza')}, nl package {package or 'default'}"

    def run_single(self, sents):
        return [self.nlp([s["forms"]]).sentences[0] for s in sents]

    def run_batch(self, sents):
        return list(self.nlp([s["forms"] for s in sents]).sentences)

    def to_ud(self, sents, out):
        res = []
        for s, sent in zip(sents, out):
            assert len(sent.words) == len(s["forms"]), s["id"]
            ws = [{"id": i + 1, "form": w.text, "lemma": w.lemma or "_", "upos": w.upos or "_", "xpos": w.xpos or "_",
                   "feats": w.feats or "_", "head": w.head, "deprel": w.deprel} for i, w in enumerate(sent.words)]
            res.append({"id": s["id"], "words": ws})
        return res

    def to_ents(self, sents, out):
        res = []
        for s, sent in zip(sents, out):
            tags = [t.ner or "O" for t in sent.tokens]
            spans, cur = [], None
            for i, tag in enumerate(tags):
                if tag == "O":
                    cur = None
                    continue
                if tag[0] in "SB" or cur is None or cur[2] != tag[2:]:
                    cur = [i, i + 1, tag[2:]]
                    spans.append(cur)
                else:
                    cur[1] = i + 1
                if tag[0] in "SE":
                    cur = None
            res.append({"id": s["id"], "ents": spans})
        return res


def make_system(system, name):
    if system == "spacy":
        return Spacy(os.environ.get("SPACY_MODEL", "nl_core_news_md"))
    if system == "stanza":
        return Stanza(None, name == "ned")
    return Stanza("alpino", name == "ned")


# ------------------------------------------------------------------ Glossator
def glossator_input(sents, path):
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for s in sents:
            f.write(" ".join(s["forms"]) + "\n")


def glossator_command(args, infile, outfile):
    """The binary writes CoNLL-U to stdout."""
    return [args.binary, "--model-dir", args.model_dir, "--format", "conllu", "--pretokenized", "--threads", "1"] + (["--raw-lemmas"] if args.raw_lemmas else []) + [infile], True


def run_glossator(args, sents, outfile):
    infile = outfile + ".in.txt"
    glossator_input(sents, infile)
    cmd, to_stdout = glossator_command(args, infile, outfile)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8")
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        sys.exit(f"glossator failed: {r.stderr[-2000:]}")
    if to_stdout:
        with open(outfile, "w", encoding="utf8", newline="\n") as f:
            f.write(r.stdout)
    return dt


def join_split_sentences(out, sents):
    """If the tool cut a long input line into several sentences, put consecutive output sentences back together
    (word ids and heads are renumbered per piece, so a head that points across the cut stays as the tool wrote it)."""
    res, j = [], 0
    for s in sents:
        ws, n = [], len(s["forms"])
        while len(ws) < n and j < len(out):
            off = len(ws)
            for w in out[j]["words"]:
                w = dict(w)
                if off:
                    w["id"] += off
                    if w["head"]:
                        w["head"] += off
                ws.append(w)
            j += 1
        res.append({"id": s["id"], "text": None, "words": ws})
    assert j == len(out), "more output sentences than input"
    return res


def ents_from_conllu_misc(sents_out):
    """Entities from NER=B-PER / NER=I-PER in the MISC column, as spans."""
    res = []
    for s in sents_out:
        tags = []
        for w in s["words"]:
            m = re.search(r"(?:^|\|)NER=([^|]+)", w.get("misc") or "_")
            tags.append(m.group(1) if m else "O")
        res.append(spans_from_bio(tags))
    return res


# ------------------------------------------------------------------ predict
def cmd_predict(a):
    sents = load_set(a.data, a.set)
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    stem = os.path.join(a.out, "preds", f"{a.system}_{a.set}")
    if a.system == "glossator":
        stem = os.path.join(a.out, "preds", f"glossator-{a.glossator}_{a.set}")
        run_glossator(a, sents, stem + ".conllu")
        out = join_split_sentences(read_conllu(stem + ".conllu"), sents)
        assert len(out) == len(sents), f"{len(out)} sentences returned for {len(sents)}"
        for s, o in zip(sents, out):
            assert [w["form"] for w in o["words"]] == s["forms"], f"token mismatch in {s['id']}"
        if a.set == "ned":
            ents = ents_from_conllu_misc(out)
            with open(stem + ".jsonl", "w", encoding="utf8") as f:
                for s, e in zip(sents, ents):
                    f.write(json.dumps({"id": s["id"], "ents": [list(x) for x in e]}, ensure_ascii=False) + "\n")
        else:
            for s, o in zip(sents, out):
                o["id"] = s["id"]
            write_conllu(stem + ".conllu", out)
        print("wrote", stem)
        return
    sysobj = make_system(a.system, a.set)
    out = sysobj.run_single(sents)
    if a.set == "ned":
        with open(stem + ".jsonl", "w", encoding="utf8") as f:
            for r in sysobj.to_ents(sents, out):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        write_conllu(stem + ".conllu", sysobj.to_ud(sents, out))
    json.dump({"version": sysobj.version}, open(stem + ".version.json", "w"))
    print("wrote", stem, sysobj.version)


# ------------------------------------------------------------------ score
def ud_text(sents, strict):
    lines = []
    for s in sents:
        for w in s["words"]:
            dep = w["deprel"].replace(":", "_") if strict else w["deprel"]
            lines.append("\t".join(str(x) for x in (w["id"], w["form"], w["lemma"] or "_", w["upos"], w.get("xpos") or "_",
                                                    w["feats"] or "_", w["head"], dep, "_", "_")))
        lines.append("")
    return "\n".join(lines) + "\n"


def cmd_score(a):
    sys.path.insert(0, a.data)
    import conll18_ud_eval as E
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    tag = a.pred_name or a.system
    if a.set == "ned":
        return score_ner(a, tag)
    gold = read_conllu(os.path.join(a.data, FILES[a.set]))
    pred = read_conllu(os.path.join(a.out, "preds", f"{tag}_{a.set}.conllu"))
    assert len(gold) == len(pred)
    dirty = read_exclusions().get(a.set, set())
    res = {"system": tag, "set": a.set}
    for subset, keep in (("all", lambda g: True), ("clean", lambda g: g["id"] not in dirty)):
        pairs = [(g, p) for g, p in zip(gold, pred) if keep(g)]
        G, P = [g for g, _ in pairs], [p for _, p in pairs]
        for g, p in pairs:
            assert [w["form"] for w in g["words"]] == [w["form"] for w in p["words"]], g["id"]
        sc = E.evaluate(E.load_conllu(io.StringIO(ud_text(G, False))), E.load_conllu(io.StringIO(ud_text(P, False))))
        st = E.evaluate(E.load_conllu(io.StringIO(ud_text(G, True))), E.load_conllu(io.StringIO(ud_text(P, True))))
        res[subset] = {"sentences": len(G), "words": sc["Words"].gold_total,
                       "UPOS": 100 * sc["UPOS"].f1, "UFeats": 100 * sc["UFeats"].f1, "Lemmas": 100 * sc["Lemmas"].f1,
                       "UAS": 100 * sc["UAS"].f1, "LAS": 100 * sc["LAS"].f1, "LAS_strict": 100 * st["LAS"].f1}
    json.dump(res, open(os.path.join(a.out, "results", f"{tag}_{a.set}.json"), "w"), indent=1)
    c = res["clean"]
    print(tag, a.set, "clean", c["sentences"], " ".join(f"{k}={c[k]:.2f}" for k in ("UPOS", "UFeats", "Lemmas", "UAS", "LAS")))


def prf(tp, p, g):
    pr, rc = tp / p if p else 0.0, tp / g if g else 0.0
    return {"P": 100 * pr, "R": 100 * rc, "F1": 100 * 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "gold": g, "pred": p, "tp": tp}


def ner_score(gold, pred, masked):
    types = ("PER", "ORG", "LOC")
    c = {t: [0, 0, 0] for t in types}
    for gs, ps in zip(gold, pred):
        miscs = [(s, e) for s, e, t in gs if t == "MISC"]
        gset = {x for x in gs if x[2] in types}
        pset = {x for x in ps if x[2] in types}
        if masked:   # a predicted span that overlaps a gold MISC span is ignored instead of counted as an error
            pset = {x for x in pset if x in gset or not any(x[0] < e and s < x[1] for s, e in miscs)}
        for t in types:
            gt, pt = {x for x in gset if x[2] == t}, {x for x in pset if x[2] == t}
            c[t][0] += len(gt & pt)
            c[t][1] += len(pt)
            c[t][2] += len(gt)
    res = {t: prf(*c[t]) for t in types}
    res["overall"] = prf(*(sum(c[t][i] for t in types) for i in range(3)))
    return res


def score_ner(a, tag):
    gold_s = read_conll02(os.path.join(a.data, FILES["ned"]))
    gold = [spans_from_bio(s["tags"]) for s in gold_s]
    rows = {}
    for line in open(os.path.join(a.out, "preds", f"{tag}_ned.jsonl"), encoding="utf8"):
        r = json.loads(line)
        rows[r["id"]] = [tuple(x) for x in r["ents"]]
    pred = [rows[s["id"]] for s in gold_s]
    res = {"system": tag, "set": "ned", "sentences": len(gold),
           "gold_spans": {t: sum(1 for g in gold for x in g if x[2] == t) for t in ("PER", "ORG", "LOC", "MISC")},
           "words": sum(len(s["forms"]) for s in gold_s)}
    res["strict"] = ner_score(gold, pred, False)
    res["masked"] = ner_score(gold, pred, True)
    n_anon = sum(1 for ps in pred for x in ps if x[2] == "ANON")
    if n_anon or tag.startswith("glossator"):
        res["anon_predicted"] = n_anon
        res["strict_anon_as_per"] = ner_score(gold, [[(s, e, "PER" if t == "ANON" else t) for s, e, t in ps] for ps in pred], False)
    json.dump(res, open(os.path.join(a.out, "results", f"{tag}_ned.json"), "w"), indent=1)
    print(tag, "ned strict", {k: round(v["F1"], 1) for k, v in res["strict"].items()}, "masked overall", round(res["masked"]["overall"]["F1"], 1))


# ------------------------------------------------------------------ speed
def cmd_speed(a):
    sents = load_set(a.data, "alpino")
    nwords = sum(len(s["forms"]) for s in sents)
    os.makedirs(os.path.join(a.out, "speed"), exist_ok=True)
    result = {"system": a.system, "sentences": len(sents), "words": nwords, "threads": 1, "passes": a.passes}
    if a.system == "glossator":
        result["system"] = f"glossator-{a.glossator}"
        if a.glossator == "rust":
            # whole-process wall time on the file, minus the wall time on a one-sentence file (start-up and model load)
            tmp = os.path.join(a.out, "speed", "tmp_out.conllu")
            base = [run_glossator(a, sents[:1], tmp) for _ in range(a.passes)]
            full = [run_glossator(a, sents, tmp) for _ in range(a.passes)]
            secs = [f - statistics.median(base) for f in full]
            result["mode"] = "file"
            result["note"] = "process wall time minus start-up measured on a one-sentence file"
            modes = {"file": secs}
        else:
            tmp = os.path.join(a.out, "speed", "tmp_out.conllu")
            run_glossator(a, sents, tmp)
            secs = json.load(open(tmp + ".time.json"))["seconds"]
            result["mode"] = "single"
            result["note"] = "one sentence at a time, timed inside the process after warm-up"
            modes = {"single": secs}
    else:
        sysobj = make_system(a.system, "alpino")
        result["version"] = sysobj.version
        modes = {}
        sysobj.run_single(sents[:20])   # warm-up
        for mode, fn in (("single", sysobj.run_single), ("batch", sysobj.run_batch)):
            ts = []
            for _ in range(a.passes):
                t0 = time.perf_counter()
                fn(sents)
                ts.append(time.perf_counter() - t0)
            modes[mode] = ts
    result["modes"] = {m: {"seconds": ts, "median_seconds": statistics.median(ts), "sent_per_s": len(sents) / statistics.median(ts),
                           "words_per_s": nwords / statistics.median(ts)} for m, ts in modes.items()}
    json.dump(result, open(os.path.join(a.out, "speed", f"{result['system']}.json"), "w"), indent=1)
    for m, v in result["modes"].items():
        print(result["system"], m, f"{v['sent_per_s']:.1f} sent/s {v['words_per_s']:.0f} words/s")


# ------------------------------------------------------------------ agreement between two prediction files
def cmd_agree(a):
    """Share of tokens on which two CoNLL-U prediction files agree, per column."""
    A, B = read_conllu(a.file_a), read_conllu(a.file_b)
    cols = ("lemma", "upos", "feats", "head", "deprel", "ner")
    same, n, whole = {c: 0 for c in cols}, 0, 0
    for x, y in zip(A, B):
        for u, v in zip(x["words"], y["words"]):
            for w in (u, v):
                m = re.search(r"(?:^|\|)NER=([^|]+)", w["misc"])
                w["ner"] = m.group(1) if m else "O"
            n += 1
            ok = True
            for c in cols:
                same[c] += u[c] == v[c]
                ok &= u[c] == v[c]
            whole += ok
    out = {c: 100 * same[c] / n for c in cols}
    out["all_columns"] = 100 * whole / n
    out["tokens"] = n
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ report
ORDER = ["glossator-rust", "spacy", "stanza", "stanza-alpino"]
NAMES = {"glossator-rust": "Glossator",
         "spacy": "spaCy nl_core_news_md", "spacy-lg": "spaCy nl_core_news_lg", "stanza": "Stanza nl, default package",
         "stanza-alpino": "Stanza nl, package alpino"}


def cmd_report(a):
    rd = os.path.join(a.out, "results")
    res = {}
    for fn in sorted(os.listdir(rd)):
        r = json.load(open(os.path.join(rd, fn), encoding="utf8"))
        res.setdefault(r["set"], {})[r["system"]] = r
    speed = {}
    sd = os.path.join(a.out, "speed")
    if os.path.isdir(sd):
        for fn in sorted(os.listdir(sd)):
            if fn.endswith(".json") and not fn.endswith("time.json"):
                r = json.load(open(os.path.join(sd, fn)))
                speed[r["system"]] = r
    order = [s for s in ORDER + ["spacy-lg"] if any(s in v for v in res.values()) or s in speed]
    md = ["# Results", ""]
    for name, title in (("alpino", "UD Dutch Alpino test"), ("lassysmall", "UD Dutch LassySmall test")):
        for subset, label in (("clean", "overlapping sentences removed"), ("all", "all sentences")):
            rows = [(s, res[name][s][subset]) for s in order if s in res.get(name, {})]
            if not rows:
                continue
            md += [f"## {title}, {label}: {rows[0][1]['sentences']} sentences, {rows[0][1]['words']} words", "",
                   "| system | UPOS | UFeats | Lemma | UAS | LAS |", "|---|---|---|---|---|---|"]
            md += [f"| {NAMES[s]} | {r['UPOS']:.2f} | {r['UFeats']:.2f} | {r['Lemmas']:.2f} | {r['UAS']:.2f} | {r['LAS']:.2f} |" for s, r in rows]
            md.append("")
    if "ned" in res:
        any_r = next(iter(res["ned"].values()))
        md += [f"## CoNLL-2002 Dutch ned.testb: {any_r['sentences']} sentences, {any_r['words']} words, gold entities {any_r['gold_spans']}", ""]
        for view, label in (("strict", "gold MISC counted as O"), ("masked", "predictions on gold MISC ignored")):
            md += [f"Entity F1 ({label}).", "", "| system | PER | ORG | LOC | overall |", "|---|---|---|---|---|"]
            md += [f"| {NAMES[s]} | {res['ned'][s][view]['PER']['F1']:.1f} | {res['ned'][s][view]['ORG']['F1']:.1f} | "
                   f"{res['ned'][s][view]['LOC']['F1']:.1f} | {res['ned'][s][view]['overall']['F1']:.1f} |" for s in order if s in res["ned"]]
            md.append("")
    if speed:
        md += ["## Speed on the Alpino test file, one CPU thread, model load excluded, median of passes", "",
               "| system | mode | sentences/s | words/s |", "|---|---|---|---|"]
        for s in order:
            for m, v in speed.get(s, {}).get("modes", {}).items():
                md.append(f"| {NAMES[s]} | {m} | {v['sent_per_s']:.1f} | {v['words_per_s']:.0f} |")
        md.append("")
    open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf8").write("\n".join(md))
    json.dump({"accuracy": res, "speed": speed}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print("wrote RESULTS.md and results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("predict", cmd_predict), ("score", cmd_score), ("speed", cmd_speed), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--data", default="data", help="directory with the test files and conll18_ud_eval.py")
        p.add_argument("--out", default="work", help="directory for predictions, results and timings")
        if name != "report":
            p.add_argument("--system", required=True, choices=SYSTEMS)
            p.add_argument("--glossator", choices=("rust",), default="rust")
            p.add_argument("--binary", default="glossator")
            p.add_argument("--raw-lemmas", action="store_true", help="keep the '_' markers in lemmas, as the UD files write them")
            p.add_argument("--model-dir")
        if name in ("predict", "score"):
            p.add_argument("--set", required=True, choices=tuple(FILES))
        if name == "score":
            p.add_argument("--pred-name", help="prediction file stem if it differs from --system (for example glossator-rust, spacy-lg)")
        if name == "speed":
            p.add_argument("--passes", type=int, default=3)
    p = sub.add_parser("agree")
    p.set_defaults(fn=cmd_agree)
    p.add_argument("file_a")
    p.add_argument("file_b")
    a = ap.parse_args()
    if getattr(a, "passes", None) is None:
        a.passes = 0
    a.fn(a)


if __name__ == "__main__":
    main()

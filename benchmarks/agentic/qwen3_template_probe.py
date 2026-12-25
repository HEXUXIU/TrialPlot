"""Paired template/grammar diagnosis on frozen, previously inspected briefs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from modal_intent_ab import CASES, SYSTEM, ARCHIVE, CLI, CAP, invoke, sha, score
from modal_intent_encoding import prompt_for, semantic_decode, SEMANTIC_GRAMMAR
from modal_intent_model_size import MODEL4, REVISION4

PRIOR_SHA = "8f3bfb7544dadfa34a6cd69f4f3f5b9dde67b0a25c702e44c24a8d329e51b3a1"
# Qwen/Qwen3-4B tokenizer_config.json's enable_thinking=False generation suffix.
PREFIX = "<think>\n\n</think>\n\n"
ARMS = ("native_grammar", "raw_free", "native_free")
# First case of each frozen reference route, chosen by case order, not results.
SUBSET = tuple(next(i for i, c in enumerate(CASES) if c[2] == label) for label in "ABCDEQX")


def request(cli, model, prompt, *, arm, decode=semantic_decode, system=SYSTEM):
    with tempfile.TemporaryDirectory() as fresh:
        r = invoke(cli, model, fresh, prompt, decode=decode, system=system,
                   grammar=SEMANTIC_GRAMMAR if arm == "native_grammar" else None,
                   assistant_prefix=PREFIX if arm.startswith("native") else "")
    # Free output may contain irrelevant text rather than the requested label.
    # Keep hash and length, not unsolicited model commentary. No parser repair.
    raw = r.pop("stdout", None)
    if raw is not None:
        r["stdout_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        r["stdout_chars"] = len(raw)
    return r


def run(a):
    for path, pin in ((a.cli, CLI), (a.model, MODEL4), (a.archive, ARCHIVE), (a.prior, PRIOR_SHA)):
        if sha(path) != pin:
            raise ValueError("runtime or prior fingerprint mismatch")
    prior = json.loads(a.prior.read_text())
    old = prior["new_4B"]["records"]
    if len(old) != len(CASES):
        raise ValueError("prior case count mismatch")
    rows = []
    cli, model = a.cli.resolve(), a.model.resolve()
    # A positive control verifies ordinary text generation without a route grammar.
    controls = [request(cli, model, p, arm="native_free",
                        decode=lambda s: s if s == "4" else None,
                        system="Answer the arithmetic question with one numeral only.")
                for p in ("2 + 2 = ?", "二加二等于几？只回答一个数字。")]
    for i, (name, brief, gold) in enumerate(CASES):
        prompt = prompt_for(brief, "names", False)
        before = old[i]
        base = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if (before["case"], before["gold"], before["request"]["prompt"]) != (name, gold, base):
            raise ValueError("frozen prompt or reference changed")
        offset = i % len(ARMS)
        arms = ARMS[offset:] + ARMS[:offset] if i in SUBSET else ("native_grammar",)
        rs = {}
        for arm in arms:
            r = request(cli, model, prompt, arm=arm)
            expected = base + (PREFIX if arm.startswith("native") else "")
            if r["prompt_sha256"] != hashlib.sha256(expected.encode()).hexdigest():
                raise ValueError("prompt bytes changed")
            rs[arm] = r
        rows.append(dict(case=name, gold=gold, prior_choice=before["request"]["choice"], requests=rs))
        print("completed", i + 1, "cases", file=sys.stderr, flush=True)
    def summarize(indices, arm):
        counts = Counter()
        for i in indices:
            row = rows[i]
            result = row["prior_choice"] if arm == "raw_grammar_prior" else row["requests"][arm]["choice"]
            counts.update(score(result, row["gold"]))
        return dict(counts)
    return dict(scope="previously_inspected_development_template_grammar_diagnostic",
                model_sha256=MODEL4, revision=REVISION4, prior_sha256=PRIOR_SHA,
                cli_sha256=CLI, archive_sha256=ARCHIVE, seed=43, temperature=0,
                context=512, threads=4, generation_cap=CAP, timeout_seconds=30,
                assistant_prefix=PREFIX, subset_indices=list(SUBSET),
                calls=sum(len(r["requests"]) for r in rows)+len(controls),
                arithmetic_controls=controls,
                subset={a:summarize(SUBSET,a) for a in ("raw_grammar_prior",*ARMS)},
                full={a:summarize(range(len(CASES)),a) for a in ("raw_grammar_prior","native_grammar")},
                records=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cli", "model", "archive", "prior"):
        p.add_argument("--"+k, type=Path, required=True)
    print(json.dumps(run(p.parse_args()), ensure_ascii=False, sort_keys=True, separators=(",",":")))

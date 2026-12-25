import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from qwen3_template_probe import (run, request, CASES, SUBSET, PREFIX, ARMS, SYSTEM,
                                  CLI, ARCHIVE, MODEL4, PRIOR_SHA, SEMANTIC_GRAMMAR)


class Qwen3TemplateProbeTest(unittest.TestCase):
    def test_balanced_subset_and_only_defined_changes(self):
        self.assertEqual([CASES[i][2] for i in SUBSET], list("ABCDEQX"))
        prior = Path(__file__).with_name("modal-intent-4b-forward.json")
        a = SimpleNamespace(cli=Path("cli"), model=Path("model"), archive=Path("archive"), prior=prior)
        pins = {"cli":CLI, "model":MODEL4, "archive":ARCHIVE, prior.name:PRIOR_SHA}
        calls = []
        def fake(cli, model, cwd, content, *, decode, system, grammar, assistant_prefix):
            prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"+assistant_prefix
            self.assertIn(assistant_prefix, ("", PREFIX))
            self.assertIn(grammar, (None, SEMANTIC_GRAMMAR))
            calls.append((content, assistant_prefix, grammar))
            return {"prompt":prompt,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
                    "choice":decode("4" if system!=SYSTEM else "clarify_goal"),"stdout":"private model commentary"}
        with patch("qwen3_template_probe.sha",side_effect=lambda p:pins[p.name]), patch(
                "qwen3_template_probe.invoke",side_effect=fake):
            result = run(a)
        self.assertEqual(result["calls"],41)
        self.assertEqual(len(calls),41)
        self.assertEqual(result["full"]["native_grammar"]["correct"],5)
        self.assertEqual(result["subset"]["native_grammar"]["correct"],1)
        self.assertEqual(result["arithmetic_controls"][0]["choice"],"4")
        self.assertNotIn("private model commentary",json.dumps(result))
        for i, row in enumerate(result["records"]):
            self.assertEqual(set(row["requests"]),set(ARMS) if i in SUBSET else {"native_grammar"})
        pins["model"]="wrong"
        with patch("qwen3_template_probe.sha",side_effect=lambda p:pins[p.name]), patch(
                "qwen3_template_probe.invoke",side_effect=AssertionError("must not call model")):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                run(a)

    def test_no_free_output_repair(self):
        # The wrapper keeps the backend's invalid decision; it does not extract
        # a route from surrounding prose or silently retry a malformed answer.
        with patch("qwen3_template_probe.invoke",return_value={"choice":None,
                "status":"invalid_json","stdout":"I choose numeric_prediction"}):
            r=request(Path("cli"),Path("model"),"brief",arm="native_free")
        self.assertIsNone(r["choice"])
        self.assertNotIn("stdout",r)
        self.assertEqual(r["stdout_chars"],27)

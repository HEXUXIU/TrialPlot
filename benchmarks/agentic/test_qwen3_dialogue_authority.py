from collections import Counter
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qwen3_dialogue_authority import (CASES, case_sha, run, prompt, SYSTEM, GRAMMAR, PREFIX,
                                       CLI, ARCHIVE, MODEL4)


class NativeAuthorityTest(unittest.TestCase):
    def test_frozen_balanced_dialogue_and_matched_native_inference(self):
        self.assertEqual(case_sha(),"17f208ca80c1c0e5fe28ec1d3bc2b318ca31212bff769b07601cfc24dda9b9e5")
        self.assertEqual(Counter(c[3] for c in CASES),dict(agree=6,revise=6,clarify=6,pause=6))
        args=SimpleNamespace(cli=Path("cli"),archive=Path("archive"),model=Path("model"))
        pins={"cli":CLI,"archive":ARCHIVE,"model":MODEL4}
        observed=[]
        def fake(cli,model,cwd,content,*,system,grammar,decode,assistant_prefix):
            self.assertEqual(system,SYSTEM)
            self.assertEqual(grammar,GRAMMAR)
            self.assertEqual(assistant_prefix,PREFIX)
            observed.append(content)
            return {"choice":decode("clarify"),"status":"valid","prompt_tokens":1,
                    "eval_runs":1,"stdout":"not to be retained"}
        with patch("qwen3_dialogue_authority.sha",side_effect=lambda p:pins[p.name]),patch(
                "qwen3_dialogue_authority.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            result=run(args)
        expected=[]
        for index,(_,earlier,latest,_) in enumerate(CASES):
            order=("bare","authority") if index%2==0 else ("authority","bare")
            expected.extend(prompt(arm,earlier,latest,index) for arm in order)
        self.assertEqual(observed,expected)
        self.assertEqual(result["calls"],48)
        self.assertEqual(result["summary"]["bare"]["correct"],6)
        self.assertEqual(result["summary"]["authority"]["correct"],6)
        self.assertEqual(result["paired"],dict(both_correct=6,neither=18))
        self.assertNotIn("not to be retained",json.dumps(result))
        self.assertEqual(result["always_clarify"]["correct"],6)

    def test_wrong_checkpoint_does_not_invoke(self):
        args=SimpleNamespace(cli=Path("cli"),archive=Path("archive"),model=Path("model"))
        with patch("qwen3_dialogue_authority.sha",return_value="invalid"),patch(
                "qwen3_dialogue_authority.invoke",side_effect=AssertionError("unexpected model call")):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                run(args)

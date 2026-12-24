import unittest
from contextlib import redirect_stderr
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modal_intent_model_size import run,MODEL15,MODEL4,REVISION4,ENCODING_SHA,ARCHIVE,CLI,CASES
from modal_intent_encoding import SEMANTIC_GRAMMAR


class ModelSizeProbeTest(unittest.TestCase):
    def test_exact_prompt_and_frozen_records_for_second_model(self):
        import hashlib
        prior=Path(__file__).with_name("modal-intent-encoding-results.json")
        for direction in ("forward","reverse"):
            a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),prior=prior,direction=direction)
            seen=[]
            def fake(cli,model,cwd,prompt,*,decode,grammar,system):
                self.assertEqual(grammar,SEMANTIC_GRAMMAR)
                full=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                seen.append(prompt)
                return {"choice":decode("clarify_goal"),"status":"valid","prompt_tokens":1,"eval_runs":1,
                        "prompt_sha256":hashlib.sha256(full.encode()).hexdigest()}
            with patch("modal_intent_model_size.sha",side_effect=lambda p:{"cli":CLI,"model":MODEL15,"archive":ARCHIVE,prior.name:ENCODING_SHA}[p.name]), \
                    patch("modal_intent_model_size.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
                result=run(a)
            self.assertEqual(len(seen),25)
            self.assertEqual(result["direction"],direction)
            self.assertEqual(result["new_1_5B"]["totals"]["correct"],5)
            self.assertEqual(sum(result["paired"].values()),25)
            self.assertEqual(result["prior_0_5B"]["totals"]["correct"],7 if direction=="forward" else 3)

    def test_invalid_route_record_is_serializable_and_counted(self):
        import hashlib,json
        prior=Path(__file__).with_name("modal-intent-encoding-results.json")
        a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),prior=prior,direction="forward")
        calls=[]
        def fake(cli,model,cwd,prompt,*,decode,grammar,system):
            full=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            calls.append(prompt)
            return {"choice":None if len(calls)==1 else "Q","status":"timeout" if len(calls)==1 else "valid",
                    "prompt_sha256":hashlib.sha256(full.encode()).hexdigest()}
        with patch("modal_intent_model_size.sha",side_effect=lambda p:{"cli":CLI,"model":MODEL15,"archive":ARCHIVE,prior.name:ENCODING_SHA}[p.name]), \
                patch("modal_intent_model_size.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            result=run(a)
        self.assertEqual(result["new_1_5B"]["choice_counts"]["INVALID"],1)
        self.assertEqual(result["new_1_5B"]["totals"]["invalid"],1)
        json.dumps(result,sort_keys=True)

    def test_altered_model_hash_stops(self):
        a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),prior=Path("prior"),direction="forward")
        with patch("modal_intent_model_size.sha",return_value="invalid"),patch("modal_intent_model_size.invoke",side_effect=AssertionError("called")):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                run(a)

    def test_pinned_4b_uses_identical_prompts_and_distinct_result_key(self):
        import hashlib
        prior=Path(__file__).with_name("modal-intent-encoding-results.json")
        a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),
                          prior=prior,direction="forward",checkpoint="4b")
        def fake(cli,model,cwd,prompt,*,decode,grammar,system):
            full=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            return {"choice":decode("clarify_goal"),"status":"valid","prompt_tokens":1,"eval_runs":1,
                    "prompt_sha256":hashlib.sha256(full.encode()).hexdigest()}
        pins={"cli":CLI,"model":MODEL4,"archive":ARCHIVE,prior.name:ENCODING_SHA}
        with patch("modal_intent_model_size.sha",side_effect=lambda p:pins[p.name]), \
                patch("modal_intent_model_size.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            r=run(a)
        self.assertEqual(r["model_sha256"],MODEL4)
        self.assertEqual(r["revision"],REVISION4)
        self.assertEqual(len(r["new_4B"]["records"]),25)
        self.assertNotIn("new_1_5B",r)
        pins["model"]=MODEL15
        with patch("modal_intent_model_size.sha",side_effect=lambda p:pins[p.name]), \
                patch("modal_intent_model_size.invoke",side_effect=AssertionError("called")):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                run(a)

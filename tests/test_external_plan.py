from pathlib import Path
import tempfile
import unittest

from agentic_automl.__main__ import _read_plan
from test_workflow import cli


class ExternalPlanTest(unittest.TestCase):
    def test_ambiguous_or_malformed_plan_never_trains(self):
        cases = (
            (br'{"dataset":"wine","data\u0073et":"digits","strategy":"entropy"}', "repeats a field"),
            (b'{"dataset":"digits","strategy":"entropy","strategy":"entropy"}', "repeats a field"),
            (b'{"dataset":"digits","strategy":"entropy"}'.ljust(4097), "exceeds 4096 bytes"),
            (b'{"dataset":"digits","strategy":"\xff"}', "UTF-8 JSON object"),
            (b'[' * 1600 + b']' * 1600, "plan must"),
        )
        with tempfile.TemporaryDirectory() as temp:
            plan = Path(temp) / "plan.json"
            output = Path(temp) / "trial"
            for content, message in cases:
                with self.subTest(message=message, size=len(content)):
                    plan.write_bytes(content)
                    proc = cli("run", "--goal", "test", "--plan", plan, "--output", output,
                               "--budget", 50, "--learners", "logistic")
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(message, proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(output.exists())

    def test_exact_byte_limit_preserves_an_unambiguous_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            plan = Path(temp) / "plan.json"
            plan.write_bytes(b'{"strategy":"entropy","dataset":"digits"}'.ljust(4096))
            self.assertEqual(_read_plan(plan), {"dataset": "digits", "strategy": "entropy"})


    def test_reviewed_catalog_plan_refuses_source_or_strategy_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan=root/"plan.json";output=root/"trial"
            plan.write_text('{"strategy":"entropy","dataset":"digits"}')
            for args,message in ((("--dataset","wine"),"dataset differs"),
                                 (("--strategy","random"),"strategy differs"),
                                 (("--csv",str(root/"unread.csv"),"--target","category"),"different CSV source")):
                proc=cli("run","--goal","test","--plan",plan,"--output",output,
                         "--budget",50,"--learners","logistic",*args)
                self.assertEqual(proc.returncode,2,proc.stderr)
                self.assertIn(message,proc.stderr)
                self.assertFalse(output.exists())
                self.assertEqual(proc.stdout,"")

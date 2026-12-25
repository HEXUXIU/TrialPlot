from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import prepush


class PrepushGate(unittest.TestCase):
    def test_cpu_command_list_matches_hosted_workflow(self):
        workflow=(prepush.ROOT/".github/workflows/ci.yml").read_text()
        exact=[tuple(line.strip().removeprefix("- run: python ").split())
               for line in workflow.splitlines() if line.strip().startswith("- run: python ") and
               not line.strip().startswith("- run: python -m pip ")]
        self.assertEqual(tuple(exact),prepush.CPU)
        browser=(prepush.ROOT/".github/workflows/desk-browser.yml").read_text()
        self.assertIn("playwright@"+prepush.PW_VERSION,browser)
        for value in prepush.PINS.values():self.assertIn(value,browser)
        for cmd in prepush.browser_commands("python","node","r","s","screens")[2:]:
            self.assertIn(cmd[1],browser)

    def test_candidate_is_binding_and_refuses_unstaged_or_untracked_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def git(*cmd):
                subprocess.run(["git",*cmd],cwd=root,check=True,capture_output=True)
            git("init");git("-c","user.name=Gate fixture","-c","user.email=fixture@example.invalid","commit","--allow-empty","-m","fixture")
            f=root/"sample";f.write_text("a");git("add","sample")
            with patch.object(prepush,"ROOT",root):
                before=prepush.candidate()
                f.write_text("b")
                with self.assertRaisesRegex(ValueError,"unstaged"):prepush.candidate()
                git("add","sample")
                self.assertNotEqual(before,prepush.candidate())
                (root/"untracked").touch()
                with self.assertRaisesRegex(ValueError,"untracked"):prepush.candidate()

    def test_wrong_fixture_and_failed_local_command_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);f=root/"fixture";f.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"pinned"):prepush.verify_fixture("raisin",f)
            import sys,os
            with self.assertRaisesRegex(RuntimeError,"failed"):
                prepush.execute([sys.executable,"-c","raise SystemExit(5)"],os.environ,root/"log")

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from agentic_automl.doctor import diagnose_workflow, WORKFLOWS
from agentic_automl.intent import ROUTES, NUMERIC_ROUTES
from agentic_automl.local_media import supports_safe_media_open


class WorkflowDoctorTest(unittest.TestCase):
    def test_route_set_and_next_actions(self):
        self.assertEqual({(name,check) for name,(_,check) in WORKFLOWS.items()},
                         set(ROUTES.values())|set(NUMERIC_ROUTES.values())|{("chronological-classification","check-table-time")})
        for name,(_,check) in WORKFLOWS.items():
            with self.subTest(name=name):
                report=diagnose_workflow((3,10,0),lambda _:None,name,
                                         media_support=lambda:True,image_codecs=lambda _:True)
                self.assertEqual(report["state"],"workflow_checks_passed")
                self.assertEqual(report["next_read_only_check"],check)
                self.assertFalse(report["training_started"])

    def test_missing_pillow_does_not_break_table_or_audio(self):
        def probe(name):
            if name.startswith("PIL"):
                raise ModuleNotFoundError("private path",name="PIL")
        for name in ("table-classification","audio-classification"):
            r=diagnose_workflow((3,10,0),probe,name,media_support=lambda:True)
            self.assertEqual(r["state"],"workflow_checks_passed")
        r=diagnose_workflow((3,10,0),probe,"image-classification",media_support=lambda:True)
        self.assertEqual(r["base_state"],"imports_ok")
        self.assertEqual(r["state"],"setup_needed")
        self.assertEqual(r["unavailable"],[{"module":"PIL","reason":"not_installed"}])
        self.assertIsNone(r["next_read_only_check"])
        self.assertNotIn("private",repr(r))

    def test_missing_media_capability_not_fixed_by_optional_package(self):
        def probe(name):
            self.assertFalse(name.startswith("PIL"))
        for workflow in ("image-classification","audio-classification"):
            r=diagnose_workflow((3,10,0),probe,workflow,media_support=lambda:False,language="zh")
            self.assertEqual(r["state"],"platform_not_supported")
            self.assertEqual(r["media_folder_capability"],"unsupported")
            self.assertIsNone(r["next_read_only_check"])
            self.assertIn("不会自动配置",r["next_step"])
        safe=SimpleNamespace(open=os.open,supports_dir_fd={os.open},O_NOFOLLOW=1,
                             O_DIRECTORY=2,O_NONBLOCK=4)
        self.assertTrue(supports_safe_media_open(safe))
        for flag in ("O_NONBLOCK","O_NOFOLLOW","O_DIRECTORY","supports_dir_fd"):
            altered=SimpleNamespace(**vars(safe))
            delattr(altered,flag)
            self.assertFalse(supports_safe_media_open(altered))

    def test_bad_codecs_and_old_python(self):
        def broken(_):
            raise OSError("private binary path")
        r=diagnose_workflow((3,10,0),lambda _:None,"image-classification",
                             media_support=lambda:True,image_codecs=broken)
        self.assertEqual(r["state"],"setup_needed")
        self.assertEqual(r["image_codecs"],"unavailable")
        self.assertNotIn("private",repr(r))
        r=diagnose_workflow((3,9,0),lambda _:self.fail("imported below minimum"),
                            "image-classification",language="zh")
        self.assertEqual(r["state"],"python_too_old")
        self.assertIn("3.10",r["next_step"])
        self.assertIsNone(r["next_read_only_check"])

    def test_real_cli_scoped_and_base_backward_compatible(self):
        root=Path(__file__).resolve().parents[1]
        def call(*args):
            return subprocess.run([sys.executable,"-B","-m","agentic_automl.doctor",*args],
                                  cwd=root,capture_output=True,text=True,timeout=30)
        base=call()
        scoped=call("--workflow","table-classification","--language","zh")
        self.assertEqual((base.returncode,scoped.returncode),(0,0))
        self.assertEqual(json.loads(base.stdout)["state"],"imports_ok")
        result=json.loads(scoped.stdout)
        self.assertEqual(result["state"],"workflow_checks_passed")
        self.assertIn("现在不会训练",result["next_step"])
        self.assertEqual(call("--workflow","not-supported").returncode,2)

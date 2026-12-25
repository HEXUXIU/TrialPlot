from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from agentic_automl import readiness


class ReadinessTests(unittest.TestCase):
    def injected(self,missing=(),broken=(),over=None,media=True):
        versions=dict(numpy="2.2.0",scipy="1.17.0",**{"scikit-learn":"1.8.0"},joblib="1.6.0",threadpoolctl="3.6.0",Pillow="13.0.0",**{"agentic-automl":"0.4.0"})
        versions.update(over or {})
        def version(name):
            if name in missing:raise PackageNotFoundError(name)
            return versions[name]
        def load(name):
            if name in broken:raise OSError("private path or binary detail")
            return SimpleNamespace(__version__=versions[{"sklearn":"scikit-learn","PIL":"Pillow"}.get(name,name)])
        probes={name:lambda:None for name in ("desk","table","numeric","text","forecast","image")}
        return dict(version=version,import_module=load,python=(3,12,0),probes=probes,media_support=lambda:media)

    def test_optional_image_not_required_but_explicit_requirement_blocks(self):
        inputs=self.injected(missing=("Pillow",))
        self.assertEqual(readiness.report(**inputs)["state"],"ready_for_local_checks")
        r=readiness.report(**inputs,require_images=True)
        self.assertEqual(r["state"],"setup_needed")
        self.assertEqual(r["optional_image_dependency"]["status"],"missing")
        self.assertEqual(r["discussion"]["status"],"optional_not_configured")
        self.assertEqual(readiness.report(**self.injected(media=False))["workflows"][-1]["status"],"platform_not_supported")

    def test_incompatible_required_native_import_and_metadata_mismatch(self):
        r=readiness.report(**self.injected(over={"numpy":"3.0.0"},broken=("joblib",)))
        self.assertEqual(r["required_dependencies"][0]["status"],"version_not_supported")
        self.assertEqual(r["required_dependencies"][3]["status"],"cannot_import")
        self.assertEqual(r["state"],"setup_needed")
        self.assertNotIn("private path",repr(r))
        d=self.injected()
        d["import_module"]=lambda name:SimpleNamespace(__version__="different")
        self.assertEqual(readiness.report(**d)["required_dependencies"][0]["status"],"version_mismatch")

    def test_functional_probe_failure_is_not_called_ready(self):
        inputs=self.injected()
        def broken():raise ValueError("private diagnostic")
        inputs["probes"]["table"]=broken
        r=readiness.report(**inputs)
        self.assertEqual(r["state"],"setup_needed")
        self.assertEqual(r["workflows"][1]["status"],"native_check_failed")
        self.assertNotIn("private diagnostic",repr(r))

    def test_provider_header_check_does_not_execute_or_echo_paths(self):
        with TemporaryDirectory() as d:
            root=Path(d);backend=root/"private-executable";model=root/"private-model"
            backend.write_text("#!/bin/sh\nexit 5");backend.chmod(0o700)
            model.write_bytes(b"GGUF-not-real-weights")
            r=readiness.report(**self.injected(),backend=backend,model=model)
            self.assertEqual(r["discussion"]["status"],"files_found_not_run")
            self.assertFalse(r["discussion"]["execution_tested"])
            self.assertNotIn(str(root),repr(r))
            model.write_bytes(b"no!")
            self.assertEqual(readiness.report(**self.injected(),backend=backend,model=model)["discussion"]["status"],"files_not_ready")

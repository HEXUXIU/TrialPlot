"""Installed doctor and loopback onboarding check; no actual model training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

from smoke_web_plan_routes import LocalDesk


def invoke(python,root,args,*,block=None,status=0):
    # Exercise the installed CLI while forcibly refusing Python socket
    # operations. The provider files below are explicitly fictional fixtures.
    code="""
import socket,sys
def denied(*a,**k):raise RuntimeError("network prohibited for readiness smoke")
socket.create_connection=socket.getaddrinfo=socket.gethostbyname=denied
for name in ("connect","connect_ex","bind","listen","sendto","sendmsg"):
    if hasattr(socket.socket,name):setattr(socket.socket,name,denied)
if sys.argv[1]=="Pillow":
    import importlib.metadata as m
    original=m.version
    def version(name):
        if name=="Pillow":raise m.PackageNotFoundError(name)
        return original(name)
    m.version=version
elif sys.argv[1]=="numpy":
    import importlib.metadata as m
    original=m.version
    def version(name):return "99.0.0" if name=="numpy" else original(name)
    m.version=version
from agentic_automl.__main__ import main
sys.argv=["agentic-automl","doctor",*sys.argv[2:]]
main()
"""
    p=subprocess.run([python,"-I","-c",code,block or "",*args],cwd=root,capture_output=True,text=True,timeout=40,
                     env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
    assert p.returncode==status,(p.returncode,p.stderr,p.stdout[:200])
    r=json.loads(p.stdout)
    assert not r["network_used"] and not r["training_started"] and not r["installed_anything"]
    return r


def smoke(python):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        result=invoke(python,root,["--language","zh","--require-images"])
        assert result["state"]=="ready_for_local_checks" and all(w["status"]=="checked" for w in result["workflows"])
        assert result["discussion"]["status"]=="optional_not_configured"
        optional=invoke(python,root,[],block="Pillow")
        assert optional["state"]=="ready_for_local_checks" and optional["optional_image_dependency"]["status"]=="missing"
        required=invoke(python,root,["--require-images"],block="Pillow",status=2)
        assert required["state"]=="setup_needed"
        invalid=invoke(python,root,[],block="numpy",status=2)
        assert invalid["required_dependencies"][0]["status"]=="version_not_supported"
        # Check the same installed project in a real interpreter with no site
        # packages; inject only the package's module directory, not dependencies.
        installed=subprocess.check_output([python,"-I","-c","import pathlib,agentic_automl;print(pathlib.Path(agentic_automl.__file__).parent)"],cwd=root,text=True).strip()
        isolated=root/"isolated";isolated.mkdir()
        shutil.copytree(installed,isolated/"agentic_automl")
        missing=subprocess.run([python,"-S","-c","import runpy,sys;sys.path.insert(0,sys.argv[1]);sys.argv=['agentic-automl','doctor'];runpy.run_module('agentic_automl',run_name='__main__')",str(isolated)],cwd=root,capture_output=True,text=True,timeout=30)
        assert missing.returncode==2,missing.stderr
        missing_report=json.loads(missing.stdout)
        assert all(x["status"]=="missing" for x in missing_report["required_dependencies"])
        # External execution would create a marker; doctor must only check
        # the explicitly nominated executable and four-byte GGUF header.
        backend=root/"fictional-backend";backend.write_text("#!/bin/sh\ntouch '"+str(root/"oops")+"'\n");backend.chmod(0o700)
        model=root/"fictional.gguf";model.write_bytes(b"GGUF-fake-header-not-a-model")
        files=invoke(python,root,["--discussion-backend",str(backend),"--discussion-model",str(model)])
        assert files["discussion"]["status"]=="files_found_not_run" and not files["discussion"]["execution_tested"] and not (root/"oops").exists()
        model.write_bytes(b"wrong")
        bad=invoke(python,root,["--discussion-backend",str(backend),"--discussion-model",str(model)])
        assert bad["discussion"]["status"]=="files_not_ready"
        desk=LocalDesk(python,root)
        try:
            before=desk.request("GET","/api/desk")
            assert before["idea"] is None and not (root/"desk.sqlite").exists()
            http=desk.request("GET","/api/readiness")
            assert http["state"]==result["state"] and http["workflows"]==result["workflows"]
            assert desk.request("GET","/api/desk")==before and not (root/"desk.sqlite").exists()
        finally:desk.close()
        return {"python":result["python"],"trialplot_version":result["trialplot_version"],
                "required_dependencies":result["required_dependencies"],"image":result["optional_image_dependency"],
                "native_checks":result["workflows"],"network_blocked_for_cli":True,"no_training_or_install":True,
                "actual_no_site_packages_refused":True,"injected_unsupported_version_refused":True,
                "injected_missing_optional_does_not_block_others":True,"required_images_missing_fails":True,
                "fictional_provider_header_only_no_execution":True,"invalid_provider_refused":True,
                "http_native_equivalent_no_idea_or_database_created":True}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python),ensure_ascii=False,indent=2,sort_keys=True))

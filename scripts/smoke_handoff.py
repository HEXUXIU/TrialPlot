"""Installed-package coordinator walkthrough; invented ideas, no real data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

GUARD = """
import runpy,sys
if sys.argv.pop(1)=="no-ml":
    class Block:
        def find_spec(self,name,*args):
            if name.split('.')[0] in {'numpy','scipy','sklearn','joblib','PIL','torch','pandas'}:
                raise RuntimeError('unexpected ML import')
    sys.meta_path.insert(0,Block())
def block(event,args):
    if event.startswith("socket."): raise RuntimeError("unexpected socket")
sys.addaudithook(block)
runpy.run_module("agentic_automl",run_name="__main__",alter_sys=True)
"""


def call(cwd, args, code=0, allow_ml=False):
    result=subprocess.run([sys.executable,"-I","-B","-c",GUARD,
                           "ml" if allow_ml else "no-ml",*args],cwd=cwd,
                          env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),
                          capture_output=True,text=True,timeout=30)
    if result.returncode!=code:
        raise RuntimeError(f"{args[0]} returned {result.returncode}, expected {code}: {result.stderr}")
    return json.loads(result.stdout)


def run(expect_image):
    observed=[]
    with tempfile.TemporaryDirectory(prefix="trialplot-handoff-") as tmp:
        cwd=Path(tmp)
        path=cwd/"idea.json"
        # All approval markers in this script are invented; no human was asked.
        cases=[
            ("idea open", (), None,"discussion_open",0,None),
            ("photo pending", ("--answer-kind","category","--input-kind","image"),None,"idea_review_needed",0,None),
            ("photo stale", ("--answer-kind","category","--input-kind","image"),"stale","idea_changed",2,None),
            ("photo agreed", ("--answer-kind","category","--input-kind","image"),"exact",
             "sample_review_needed" if expect_image else "environment_needs_attention",0 if expect_image else 2,
             "check-image-data" if expect_image else None),
            ("table agreed", ("--answer-kind","category","--input-kind","table"),"exact","sample_review_needed",0,"check-csv"),
            ("number undecided", ("--answer-kind","number","--input-kind","table"),"exact","discussion_open",0,None),
            ("number agreed", ("--answer-kind","number","--input-kind","table","--numeric-answers","recorded"),"exact","sample_review_needed",0,"check-numeric-target"),
            ("number blank", ("--answer-kind","number","--input-kind","table","--numeric-answers","blank"),"exact","sample_review_needed",0,"plan-numeric-measurements"),
            ("number planned", ("--answer-kind","number","--input-kind","table","--numeric-answers","planned"),"exact","sample_review_needed",0,"check-numeric-measurement-answers"),
            ("number mixed", ("--answer-kind","number","--input-kind","table","--numeric-answers","mixed"),"exact","research_open",0,None),
            ("forecast agreed", ("--answer-kind","forecast","--input-kind","time-series","--forecast-horizon","next","--past-observations","available"),"exact","sample_review_needed",0,"check-forecast-data"),
            ("forecast not supported", ("--answer-kind","forecast","--input-kind","time-series","--forecast-horizon","multiple"),"exact","research_open",0,None),
            ("words agreed", ("--answer-kind","category","--input-kind","text"),"exact","sample_review_needed",0,"check-text-data"),
            ("recording undecided", ("--answer-kind","category","--input-kind","audio"),"exact","discussion_open",0,None),
            ("recording agreed", ("--answer-kind","category","--input-kind","audio","--audio-scope","whole-clip-category"),"exact","sample_review_needed",0,"check-audio-data"),
            ("paused", ("--answer-kind","category","--input-kind","image","--pause"),"exact","paused",0,None)]
        for name,flags,approval,state,code,next_check in cases:
            draft=call(cwd,["draft-intent","--language","zh","--goal","仅为安装测试的虚构想法",*flags])
            data=json.dumps(draft,ensure_ascii=False).encode()
            path.write_bytes(data)
            args=["prepare-handoff","--intent-draft",str(path),"--language","zh"]
            if approval is not None:
                args+=["--confirmed-intent-sha256",hashlib.sha256(data if approval=="exact" else data+b" ").hexdigest()]
            should_check=state in ("sample_review_needed","environment_needs_attention")
            r=call(cwd,args,code=code,allow_ml=should_check)
            assert r["state"]==state and r["next_read_only_check"]==next_check
            assert r["environment_checked"]==should_check
            assert not r["training_started"] and not r["training_permission"] and r["sample_review_required"]
            assert "仅为安装测试的虚构想法" not in repr(r)
            assert path.read_bytes()==data and list(cwd.iterdir())==[path]
            observed.append(dict(case=name,state=state,route=r["route"],environment_checked=should_check,
                                 next_read_only_check=next_check,training_started=False))
    return dict(scope="scripted installed package walkthrough; no real owner consent or live agent scored",
                expect_image=expect_image,records=observed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--with-images",action="store_true")
    a=p.parse_args()
    print(json.dumps(run(a.with_images),sort_keys=True,separators=(",",":")))

"""Run in an installed TrialPlot venv, outside the checkout; no real data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROGRAM = """
import sys
sys.addaudithook(lambda event,args: (_ for _ in ()).throw(AssertionError(event)) if event.startswith('socket.') else None)
if sys.argv.pop(1)=='block':
    class NoML:
        def find_spec(self,name,*args):
            if name.split('.')[0] in {'numpy','scipy','sklearn','joblib','PIL','torch','pandas'}:
                raise AssertionError(name)
    sys.meta_path.insert(0,NoML())
from agentic_automl.__main__ import main
main()
"""


def replay(root):
    state=root/"idea.sqlite"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    rows=[]
    def run(command,*args,code=0,block=True):
        p=subprocess.run([sys.executable,"-I","-B","-c",PROGRAM,
                          "block" if block else "allow",command,*map(str,args)],
                         cwd=root,env=env,capture_output=True,text=True,timeout=30)
        if p.returncode!=code:
            raise AssertionError((command,p.returncode,p.stderr))
        return json.loads(p.stdout)
    def record(name,*flags):
        r=run("record-intent-revision","--state-file",state,
              "--intent-draft",root/name,*flags)
        assert not r["training_started"] and not r["training_permission"]
        return r
    def check(case,name,token,state_expected,*,code=0,check_environment=False):
        r=run("prepare-current-handoff","--state-file",state,"--intent-draft",root/name,
              "--language","zh",*(["--confirmed-revision",token] if token else []),
              code=code,block=not check_environment)
        assert r["state"]==state_expected
        assert r["environment_checked"]==check_environment
        assert not r["training_started"] and not r["training_permission"]
        assert r["sample_review_required"]
        rows.append(dict(case=case,state=r["state"],route=r["route"],code=code,
                         environment_checked=r["environment_checked"],
                         next_read_only_check=r["next_read_only_check"]))
    for name,answer,flags in (("a.json","category",[]),("b.json","number",[]),
                              ("paused.json","category",["--pause"])):
        r=run("draft-intent","--language","zh","--goal","private invented measurement idea",
              "--answer-kind",answer,"--input-kind","table",*flags)
        (root/name).write_text(json.dumps(r,ensure_ascii=False),encoding="utf-8")
    a=record("a.json","--create")["revision"]
    assert record("a.json","--expected-revision",a)["revision"]==a
    check("pending_a","a.json",None,"idea_review_needed")
    check("confirmed_a","a.json",a,"sample_review_needed",check_environment=True)
    b=record("b.json","--expected-revision",a)["revision"]
    check("superseded_a","a.json",a,"idea_changed",code=2)
    check("pending_b","b.json",None,"idea_review_needed")
    check("confirmed_b","b.json",b,"sample_review_needed",check_environment=True)
    a2=record("a.json","--expected-revision",b)["revision"]
    assert a2 not in (a,b)
    check("reverted_a_old_token","a.json",a,"idea_changed",code=2)
    check("reverted_a_pending","a.json",None,"idea_review_needed")
    paused=record("paused.json","--expected-revision",a2)["revision"]
    check("paused","paused.json",paused,"paused")
    check("superseded_a2","a.json",a2,"idea_changed",code=2)
    a3=record("a.json","--expected-revision",paused)["revision"]
    assert len({a,b,a2,paused,a3})==5
    check("resumed_old_token","a.json",a2,"idea_changed",code=2)
    check("resumed_new_token","a.json",a3,"sample_review_needed",check_environment=True)
    assert b"private invented measurement idea" not in state.read_bytes()
    assert sorted(p.name for p in root.iterdir())==["a.json","b.json","idea.sqlite","paused.json"]
    return rows


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        a,b=replay(Path(first)),replay(Path(second))
    assert a==b
    print(json.dumps(dict(scope="installed_local_revision_guard_no_training",python=sys.version.split()[0],
                          scenarios=a,repeat_exact_without_random_tokens=True),
                     ensure_ascii=False,sort_keys=True,indent=2))

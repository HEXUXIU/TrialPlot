"""Exercise an installed TrialPlot wheel in isolated fresh offline processes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

CLI = """
import sys
sys.addaudithook(lambda event,args: (_ for _ in ()).throw(RuntimeError(event))
                 if event.startswith('socket.') else None)
from agentic_automl.__main__ import main
main()
"""


def smoke(python):
    goal="预测共享自行车下一小时的实际租用次数。"
    with tempfile.TemporaryDirectory(prefix="trialplot-desk-") as td:
        root=Path(td)
        db=root/"desk.sqlite"
        draft=root/"idea.json"
        args=("--goal",goal,"--answer-kind","forecast","--input-kind","time-series",
              "--forecast-horizon","next","--past-observations","available","--language","zh")
        results=[]

        def run(command,*flags,expected=0):
            p=subprocess.run([python,"-I","-B","-c",CLI,command,*map(str,flags)],
                             cwd=root,capture_output=True,text=True,timeout=45)
            if p.returncode!=expected:
                raise AssertionError(f"{command}: {p.returncode}: {p.stderr}")
            report=json.loads(p.stdout)
            assert report.get("training_started",False) is False
            assert report.get("training_permission",False) is False
            results.append({"command":command,"status":p.returncode,
                            "state":report["state"],
                            "environment_checked":report.get("environment_checked",False),
                            "next_read_only_check":report.get("next_read_only_check")})
            return report,p.stdout

        _,body=run("draft-intent",*args)
        draft.write_text(body,encoding="utf-8")
        saved,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--create")
        original=saved["revision"]
        draft.unlink()
        opened,_=run("open-desk","--state-file",db,"--language","zh")
        assert opened["idea"]["goal"]==goal and opened["revision"]==original
        assert opened["state"]=="idea_review_needed" and not opened["environment_checked"]
        checked,_=run("open-desk","--state-file",db,"--language","zh","--confirmed-revision",original)
        assert checked["state"]=="sample_review_needed" and checked["next_read_only_check"]=="check-forecast-data"
        _,paused_body=run("draft-intent",*args,"--pause")
        draft.write_text(paused_body,encoding="utf-8")
        paused,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--expected-revision",original)
        draft.unlink()
        opened,_=run("open-desk","--state-file",db,"--language","zh")
        assert opened["state"]=="paused" and opened["idea"]["goal"]==goal
        draft.write_text(body,encoding="utf-8")
        resumed,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--expected-revision",paused["revision"])
        draft.unlink()
        assert resumed["revision"]!=original
        stale,_=run("open-desk","--state-file",db,"--language","zh","--confirmed-revision",original,expected=2)
        assert stale["state"]=="idea_changed" and stale["idea"] is None and not stale["environment_checked"]
        opened,_=run("open-desk","--state-file",db,"--language","zh")
        assert opened["state"]=="idea_review_needed" and opened["idea"]["goal"]==goal
        assert [p.name for p in root.iterdir()]==["desk.sqlite"]
        version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
        return {"python":version,"scenario":"invented_goal_actual_installed_processes",
                "original_goal_sha256":hashlib.sha256(goal.encode()).hexdigest(),
                "only_state_file_remaining":True,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python),ensure_ascii=False,sort_keys=True,indent=2))

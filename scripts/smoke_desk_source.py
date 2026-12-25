"""Installed, offline desk/source discussion across separate processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_saved_desk import CLI


def smoke(python):
    goal="用历史首尔租车次数预测下一小时实际租用数。"
    with tempfile.TemporaryDirectory(prefix="trialplot-source-desk-") as td:
        root=Path(td)
        db=root/"desk.sqlite"
        draft=root/"idea.json"
        records=[]
        args=("--goal",goal,"--answer-kind","forecast","--input-kind","time-series",
              "--forecast-horizon","next","--past-observations","available","--language","zh")

        def run(command,*flags,expected=0):
            p=subprocess.run([python,"-I","-B","-c",CLI,command,*map(str,flags)],
                             cwd=root,capture_output=True,text=True,timeout=45)
            assert p.returncode==expected,(command,p.returncode,p.stderr)
            if expected:
                records.append({"command":command,"status":p.returncode})
                return None,p.stdout
            r=json.loads(p.stdout)
            assert not r.get("downloaded",False) and not r.get("training_started",False)
            assert not r.get("training_permission",False)
            card=r.get("current_source")
            if card:
                review=card["review"]
                assert review["goal"]==goal and not review["downloaded"] and not review["training_started"]
                assert review["source_candidate"]["rows"]==8760
            records.append({"command":command,"status":p.returncode,
                "state":r["state"],"card_state":card["review"]["state"] if card else None,
                "question":(card["review"]["question"] or {}).get("field") if card else None,
                "choices":card["review"]["choices"] if card else None,
                "card_sha256":card["review_sha256"] if card else None,
                "inactive_earlier":r.get("earlier_source_inactive",False)})
            return r,p.stdout

        _,body=run("draft-intent",*args)
        draft.write_text(body,encoding="utf-8")
        saved,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--create")
        original=saved["revision"]
        draft.unlink()
        fixed=("--state-file",db,"--expected-revision",original,
               "--source","seoul-bike-hours","--target","rented_bike_count","--language","zh")
        a,_=run("save-desk-source",*fixed)
        a=a["current_source"]
        assert a["review"]["question"]["field"]=="inputs"
        reopened,_=run("open-desk","--state-file",db,"--language","zh")
        assert reopened["current_source"]==a
        b,_=run("save-desk-source",*fixed,"--expected-source-revision",a["source_revision"],"--inputs","yes")
        b=b["current_source"]
        assert b["review"]["question"]["field"]=="answer"
        run("save-desk-source",*fixed,"--expected-source-revision",a["source_revision"],"--inputs","no",expected=2)
        c,_=run("save-desk-source",*fixed,"--expected-source-revision",b["source_revision"],"--answer","yes")
        c=c["current_source"]
        assert c["review"]["question"]["field"]=="evaluation"
        d,_=run("save-desk-source",*fixed,"--expected-source-revision",c["source_revision"],"--evaluation","no")
        d=d["current_source"]
        assert d["review"]["state"]=="source_does_not_match"
        reopened,_=run("open-desk","--state-file",db,"--language","zh")
        assert reopened["current_source"]==d
        e,_=run("save-desk-source",*fixed,"--expected-source-revision",d["source_revision"],"--evaluation","yes")
        assert e["current_source"]["review"]["state"]=="source_review_ready"
        _,paused_body=run("draft-intent",*args,"--pause")
        draft.write_text(paused_body,encoding="utf-8")
        paused,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--expected-revision",original)
        draft.unlink()
        reopened,_=run("open-desk","--state-file",db,"--language","zh")
        assert reopened["state"]=="paused" and reopened["earlier_source_inactive"] and reopened["current_source"] is None
        assert [p.name for p in root.iterdir()]==["desk.sqlite"]
        version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
        return {"python":version,"scenario":"invented_goal_real_reviewed_UCI_source_metadata_no_acquisition",
                "results":records,"only_state_file_remaining":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python),ensure_ascii=False,sort_keys=True,indent=2))

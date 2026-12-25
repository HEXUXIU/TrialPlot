"""Installed offline desk-to-public-data integration on pinned Seoul archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_saved_desk import CLI

SOURCE_SHA="139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4"
CSV_SHA="626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def smoke(python,source):
    source=source.resolve()
    assert sha(source.read_bytes())==SOURCE_SHA
    goal="用历史首尔租车次数预测下一小时实际租用数。"
    with tempfile.TemporaryDirectory(prefix="trialplot-desk-prepare-") as td:
        root=Path(td)
        db=root/"desk.sqlite"
        draft=root/"idea.json"
        bundle=root/"prepared"
        direct=root/"direct"
        output=root/"proposed-model"
        stages=[]

        def run(command,*flags,expected=0):
            p=subprocess.run([python,"-I","-B","-c",CLI,command,*map(str,flags)],
                  cwd=root,capture_output=True,text=True,timeout=60)
            assert p.returncode==expected,(command,p.returncode,p.stderr)
            if expected:
                stages.append({"command":command,"status":p.returncode})
                return None,p.stdout
            r=json.loads(p.stdout)
            assert not r.get("training_started",False) and not r.get("training_permission",False)
            stages.append({"command":command,"status":p.returncode,"state":r["state"]})
            return r,p.stdout

        _,body=run("draft-intent","--goal",goal,"--answer-kind","forecast",
               "--input-kind","time-series","--forecast-horizon","next",
               "--past-observations","available","--language","zh")
        draft.write_text(body,encoding="utf-8")
        initial,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--create")
        draft.unlink()
        rev=initial["revision"]
        fixed=("--state-file",db,"--expected-revision",rev,"--source","seoul-bike-hours",
               "--target","rented_bike_count","--language","zh")
        pending,_=run("save-desk-source",*fixed)
        old=pending["current_source"]["source_revision"]
        prep=("--state-file",db,"--confirmed-revision",rev,"--source-file",source,"--output",bundle)
        run("prepare-desk-public-data",*prep,"--confirmed-source-revision",old,expected=2)
        assert not bundle.exists()
        ready,_=run("save-desk-source",*fixed,"--expected-source-revision",old,
                    "--inputs","yes","--answer","yes","--evaluation","yes")
        card=ready["current_source"]
        run("prepare-desk-public-data",*prep,"--confirmed-source-revision",old,expected=2)
        assert not bundle.exists()
        before=db.read_bytes()
        prepared,_=run("prepare-desk-public-data",*prep,"--confirmed-source-revision",card["source_revision"])
        assert db.read_bytes()==before and prepared["csv_sha256"]==CSV_SHA
        checked,_=run("check-public-bundle","--bundle",bundle)
        assert checked["csv_sha256"]==CSV_SHA and checked["source_review_sha256"]==card["review_sha256"]
        assert checked["candidate"]["rows"]==8760
        run("prepare-reviewed-public-data","--review",bundle/"source-review.json",
            "--confirmed-review-sha256",card["review_sha256"],"--source-file",source,"--output",direct)
        comparison={name:sha((bundle/name).read_bytes()) for name in
                    ("data.csv","source-manifest.json","source-review.json")}
        assert all((bundle/name).read_bytes()==(direct/name).read_bytes() for name in comparison)
        forecast,_=run("draft-public-forecast","--bundle",bundle,"--goal",goal,
                 "--output",output,"--validation-start","2018-08-01T00:00",
                 "--review-start","2018-10-01T00:00","--lag-step","1","--lag-step","24",
                 "--lag-step","168","--use-all-eligible-history")
        assert not output.exists()
        assert forecast["goal"]==goal
        version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
        return {"python":version,"scenario":"invented_goal_actual_pinned_public_archive",
                "source_sha256":SOURCE_SHA,"bundle_files":comparison,"reviewed_goal_sha256":checked["reviewed_goal_sha256"],
                "rows":checked["candidate"]["rows"],"stages":stages,
                "independent_existing_preparation_byte_equal":True,
                "desk_database_unchanged_by_preparation":True,"model_output_absent":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python,a.source),ensure_ascii=False,sort_keys=True,indent=2))

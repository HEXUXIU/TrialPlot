"""Actual pinned-source desk planning through the installed offline CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_saved_desk import CLI

CASES=(
    ("raisin","Class","用测得的葡萄干形状分辨其品种。","category","table",
     [],["--budget","80"],"47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83"),
    ("building-energy","heating_load","用模拟建筑的形状和参数估计模拟采暖负荷。","number","table",
     ["--numeric-answers","recorded"],["--budget","80"],
     "fe0016aa309d6895cf248d5cdb76ec910c5ec0efb3b0208e9fc4ad8d0b083200"),
    ("seoul-bike-hours","rented_bike_count","用首尔历史小时租车次数预测下一小时的实际租车数。","forecast","time-series",
     ["--forecast-horizon","next","--past-observations","available"],
     ["--validation-start","2018-08-01T00:00","--review-start","2018-10-01T00:00",
      "--lag-step","1","--lag-step","24","--lag-step","168","--use-all-eligible-history"],
     "626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab"),
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def smoke(python,sources):
    receipts=[]
    for case,source in zip(CASES,sources):
        source=source.resolve()
        name,target,goal,answer,inp,intent_opts,trial_opts,pin=case
        with tempfile.TemporaryDirectory(prefix="trialplot-unified-draft-") as td:
            root=Path(td);db=root/"desk.db";draft=root/"idea.json";bundle=root/"data";output=root/"model"
            records=[]
            def run(command,*args,expected=0):
                p=subprocess.run([python,"-I","-B","-c",CLI,command,*map(str,args)],
                     cwd=root,capture_output=True,text=True,timeout=60)
                if p.returncode!=expected:
                    raise AssertionError((command,p.returncode,p.stderr))
                if expected:
                    records.append({"command":command,"status":p.returncode})
                    return None,p.stdout
                r=json.loads(p.stdout)
                assert not r.get("training_started",False) and not r.get("training_permission",False)
                records.append({"command":command,"status":0,"state":r["state"]})
                return r,p.stdout
            _,body=run("draft-intent","--goal",goal,"--answer-kind",answer,"--input-kind",inp,
                       "--language","zh",*intent_opts)
            draft.write_text(body,encoding="utf-8")
            initial,_=run("save-desk","--state-file",db,"--intent-draft",draft,"--create")
            draft.unlink()
            rev=initial["revision"]
            review,_=run("save-desk-source","--state-file",db,"--expected-revision",rev,
                   "--source",name,"--target",target,"--inputs","yes","--answer","yes","--evaluation","yes","--language","zh")
            token=review["current_source"]["source_revision"]
            data,_=run("prepare-desk-public-data","--state-file",db,"--confirmed-revision",rev,
                    "--confirmed-source-revision",token,"--source-file",source,"--output",bundle)
            assert data["csv_sha256"]==pin
            plan_flags=("--state-file",db,"--expected-revision",rev,"--expected-source-revision",token,
                        "--bundle",bundle,"--output",output)
            run("draft-desk-trial",*plan_flags,expected=2)
            plan,body=run("draft-desk-trial",*plan_flags,*trial_opts)
            f=root/"plan.json";f.write_text(body,encoding="utf-8")
            check,_=run("check-desk-trial","--state-file",db,"--draft",f)
            assert check["draft_sha256"]==sha(f.read_bytes())
            native_command="draft-public-forecast" if answer=="forecast" else "draft-public-trial"
            native,_=run(native_command,"--bundle",bundle,"--goal",goal,"--output",output,*trial_opts)
            assert plan["native_draft"]==native
            if answer=="forecast":
                counts={k:v["eligible_records"] for k,v in native["audit"]["partitions"].items()}
            elif answer=="category":
                p=native["proposal"]
                counts={"training_pool_records":p["example_accounting"]["training_pool_records"],
                        "validation_records":p["validation_examples"],"review_records":p["final_test_examples"]}
            else:
                p=native["proposal"]
                counts={k:v for k,v in p.items() if k in ("training_pool_records","validation_records","review_records")}
            normalized=json.dumps(native,ensure_ascii=False,sort_keys=True,separators=(",",":")).replace(td,"<local>")
            changed,_=run("save-desk-source","--state-file",db,"--expected-revision",rev,
                   "--expected-source-revision",token,"--source",name,"--target",target,"--evaluation","no","--language","zh")
            run("check-desk-trial","--state-file",db,"--draft",f,expected=2)
            assert not output.exists()
            receipts.append({"source":name,"target":target,"csv_sha256":pin,"kind":plan["kind"],
                       "native_normalized_sha256":sha(normalized.encode()),"counts":counts,
                       "budget":native.get("budget"),"native_exact":True,"model_output_absent":True,
                       "stages":records})
    version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
    return {"python":version,"scenario":"three_actual_pinned_sources_scripted_ideas","cases":receipts}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raisin",type=Path)
    p.add_argument("energy",type=Path)
    p.add_argument("seoul",type=Path)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul)),ensure_ascii=False,sort_keys=True,indent=2))

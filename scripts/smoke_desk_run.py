"""Run three actual public-source desk trials, then independent native controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_saved_desk import CLI
from smoke_desk_trial import CASES

def sha(b):
    return hashlib.sha256(b).hexdigest()


def smoke(python,sources):
    receipts=[]
    for case,source in zip(CASES,sources):
        source=source.resolve()
        name,target,goal,answer,inp,intent_opts,trial_opts,pin=case
        with tempfile.TemporaryDirectory(prefix="trialplot-desk-run-") as td:
            root=Path(td);db=root/"desk";draft=root/"idea.json";bundle=root/"data";output=root/"model"
            records=[]
            def run(command,*args,expected=0):
                p=subprocess.run([python,"-I","-B","-c",CLI,command,*map(str,args)],
                     cwd=root,capture_output=True,text=True,timeout=180)
                if p.returncode!=expected:
                    raise AssertionError((command,p.returncode,p.stderr))
                if expected:
                    records.append({"command":command,"status":p.returncode})
                    return None,p.stdout
                r=json.loads(p.stdout)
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
            flags=("--state-file",db,"--expected-revision",rev,"--expected-source-revision",token,
                   "--bundle",bundle,"--output",output)
            plan,body=run("draft-desk-trial",*flags,*trial_opts)
            f=root/"plan.json";f.write_text(body,encoding="utf-8")
            check,_=run("check-desk-trial","--state-file",db,"--draft",f)
            run("run-desk-trial","--state-file",db,"--draft",f,"--confirmed-draft-sha256","0"*64,expected=2)
            assert not output.exists()
            before=db.read_bytes()
            done,_=run("run-desk-trial","--state-file",db,"--draft",f,"--confirmed-draft-sha256",check["draft_sha256"])
            assert db.read_bytes()==before
            assert (output/"desk-trial-draft.json").read_bytes()==f.read_bytes()
            assert done["confirmed_draft_sha256"]==sha(f.read_bytes())
            assert done["native_receipt_sha256"]==sha((output/done["native_receipt_file"]).read_bytes())
            assert done["model_report_sha256"]==sha((output/"model"/"report.json").read_bytes())
            run("run-desk-trial","--state-file",db,"--draft",f,"--confirmed-draft-sha256",check["draft_sha256"],expected=2)
            control=root/"direct"
            native_draft="draft-public-forecast" if answer=="forecast" else "draft-public-trial"
            native_run="run-public-forecast" if answer=="forecast" else "run-public-trial"
            _,native_body=run(native_draft,"--bundle",bundle,"--goal",goal,"--output",control,*trial_opts)
            n=root/"native.json";n.write_text(native_body,encoding="utf-8")
            direct,_=run(native_run,"--bundle",bundle,"--draft",n,"--confirmed-draft-sha256",sha(n.read_bytes()))
            native=done["native_result"]
            model_name={"category":"model.joblib","number":"numeric-model.joblib","forecast":"forecast-model.joblib"}[answer]
            model=(output/"model"/model_name).read_bytes()
            assert model==(control/"model"/model_name).read_bytes()
            assert (output/"model"/"split.npz").read_bytes()==(control/"model"/"split.npz").read_bytes()
            if answer=="category":
                metrics=native["report"]["test"]
                assert metrics==direct["report"]["test"]
                counts=native["report"]["existing_answer_use"]
            elif answer=="forecast":
                metrics=native["report"]["review"]
                assert metrics==direct["report"]["review"]
                counts={k:native["report"][k] for k in ("training_records","validation_records","review_records")}
            else:
                metrics=native["report"]["review"]
                assert metrics==direct["report"]["review"]
                counts={k:native["report"][k] for k in ("training_labels","validation_labels","review_labels")}
            receipts.append({"source":name,"target":target,"kind":plan["kind"],"csv_sha256":pin,
                          "model_sha256":sha(model),"model_bytes":len(model),"metrics":metrics,
                          "counts":counts,"native_model_and_split_byte_equal":True,
                          "exact_desk_draft_and_native_receipt_verified":True,"database_unchanged":True,
                          "commands":records})
    version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
    return {"python":version,"scenario":"three_actual_local_public_sources_scripted_confirmations","cases":receipts}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raisin","energy","seoul"):
        p.add_argument(name,type=Path)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul)),ensure_ascii=False,sort_keys=True,indent=2))

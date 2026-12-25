"""Installed optional title-index workflow using a real trusted local model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_installed import cli

LOCAL_ONLY = """
import runpy
import sys
def block_external(event,args):
    if event in ('socket.connect','socket.bind'):
        address=args[1]
        if not isinstance(address,tuple) or address[0]!='127.0.0.1':
            raise RuntimeError('non-loopback socket refused')
    elif event=='socket.getaddrinfo':
        if args[0]!='127.0.0.1':
            raise RuntimeError('non-loopback hostname refused')
    elif event.startswith('socket.') and event!='socket.__new__':
        raise RuntimeError('other socket operation refused: '+event)
sys.addaudithook(block_external)
runpy.run_module('agentic_automl',run_name='__main__',alter_sys=True)
"""

def local_cli(root,*flags,timeout=125):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    p=subprocess.run([sys.executable,"-I","-c",LOCAL_ONLY,*map(str,flags)],cwd=root,env=env,
                     capture_output=True,text=True,timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"local title discovery failed: {p.stderr.strip()}")
    return json.loads(p.stdout)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(catalog,backend,model,index,reference):
    ref=json.loads(reference.read_text())
    catalog_pin=ref["catalog_sha256"]
    with tempfile.TemporaryDirectory(prefix="tp-semantic-installed-") as td:
        root=Path(td)
        build=local_cli(root,"build-uci-title-index","--catalog",catalog,"--expected-catalog-sha256",catalog_pin,
                        "--output",index,"--backend",backend,"--model",model,"--trust-local-backend",timeout=450)
        assert build["vector_sha256"]==ref["matrix_sha256"] and build["title_count"]==690
        assert build["backend_stopped"] and not build["training_started"] and not build["dataset_records_downloaded"]
        manifest=build["index_manifest_sha256"]
        assert manifest==digest(index/"title-index.json")
        before={v.name:digest(v) for v in index.iterdir()}
        checked=cli(root,"check-uci-title-index","--catalog",str(catalog),"--index",str(index),
                    "--expected-index-manifest-sha256",manifest)
        assert checked["vector_sha256"]==build["vector_sha256"] and not checked["model_attempted"]
        args=("search-uci-title-index","--catalog",catalog,"--index",index,
              "--expected-index-manifest-sha256",manifest,"--backend",backend,"--model",model,"--trust-local-backend")
        records=[]
        for label in ("mushroom","bike-zh","actual-bills","unspecified","mushroom"):
            row=next(v for v in ref["records"] if v["case"]==label)
            r=local_cli(root,*args,"--goal",row["goal"])
            assert r["goal"]==row["goal"] and r["owner_review_required"] and r["backend_stopped"]
            assert [v["id"] for v in r["results"]]==[v["id"] for v in row["embedding_results"]]
            assert not r["training_started"] and not r["dataset_records_downloaded"]
            records.append(dict(case=label,result=r))
            print(label, r["total_seconds"],flush=True)
        assert records[0]["result"]["query_sha256"]==records[-1]["result"]["query_sha256"]
        assert before=={v.name:digest(v) for v in index.iterdir()}
        assert not list(root.iterdir())
        # A changed manifest pin must fail before the backend path is even resolved.
        invalid=list(args);invalid[invalid.index("--expected-index-manifest-sha256")+1]="0"*64
        invalid[invalid.index("--backend")+1]=root/"missing-backend"
        cli(root,*map(str,invalid),"--goal","unresolved research idea",expected_error="manifest changed")
    return dict(scope="installed optional semantic-title discovery; Python local loopback audit only; trusted native backend not sandboxed",
                build=build,check=checked,records=records,reference_sha256=digest(reference),
                exact_previous_title_vectors=True,five_ranks_equal=True,manifest_pin_refused_before_backend=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("catalog","backend","model","index","reference","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    result=run(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),a.index.resolve(),a.reference.resolve())
    a.output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n")

"""Local gate mirroring the hosted CPU and real browser checks, with no downloads.

Prepare fresh, installed environments first. This script never pushes, changes a
branch, installs software or fetches fixtures. See docs/prepush.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
CPU=(
    ("scripts/smoke_readiness.py",),
    ("scripts/smoke_installed.py",),
    ("scripts/smoke_installed.py","--text-only"),
    ("scripts/smoke_web_image_audit.py",),
    ("scripts/smoke_installed.py","--image-only"),
    ("-m","unittest","discover","-s","tests","-v"),
    ("-m","unittest","discover","-s","benchmarks/agentic","-v"),
    ("-m","unittest","discover","-s","benchmarks/active-learning","-v"),
    ("-m","unittest","discover","-s","benchmarks/local-workflow","-v"),
)
PINS={
    "raisin":"175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab",
    "sentiment":"afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
}
VERSIONS={"3.10","3.12"}
PW_VERSION="1.62.1"


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def command(args,*,cwd=None,env=None,capture=False):
    return subprocess.run([str(x) for x in args],cwd=ROOT if cwd is None else cwd,env=env,check=True,
                          text=True,stdout=subprocess.PIPE if capture else None)


def candidate():
    # Stop if working-tree files differ from the staged snapshot. Untracked
    # nonignored files could supply code omitted by the eventual commit.
    if command(["git","diff","--name-only"],capture=True).stdout.strip() or command(
            ["git","ls-files","--others","--exclude-standard"],capture=True).stdout.strip():
        raise ValueError("stage the complete candidate, with no unstaged or untracked nonignored files")
    head=command(["git","rev-parse","HEAD"],capture=True).stdout.strip()
    patch=subprocess.check_output(["git","diff","--cached","--binary","--no-ext-diff","HEAD"],cwd=ROOT)
    return hashlib.sha256(head.encode()+b"\0"+patch).hexdigest()


def verify_python(python):
    probe="""import json,sys,agentic_automl,importlib.metadata
from pathlib import Path
print(json.dumps({"version":f"{sys.version_info[0]}.{sys.version_info[1]}","package":str(Path(agentic_automl.__file__).resolve().parent),"dependencies":{p:importlib.metadata.version(p) for p in ("numpy","scikit-learn","joblib","threadpoolctl","Pillow")}}))"""
    found=json.loads(command([python,"-I","-c",probe],capture=True).stdout)
    installed=Path(found["package"])
    source=ROOT/"agentic_automl"
    if installed==source or source in installed.parents or not installed.is_dir():
        raise ValueError("install the candidate in a separate environment, not the source tree")
    # Wheels include package modules and browser assets. Require the same
    # set and exact content, not just a shared version string.
    def files(root):
        return {p.relative_to(root).as_posix():digest(p) for p in root.rglob("*")
                if p.is_file() and p.suffix in (".py",".html",".css",".js") and "__pycache__" not in p.parts}
    if files(source)!=files(installed):
        raise ValueError("installed package differs from staged candidate; rebuild and reinstall it")
    return found


def verify_fixture(name,path):
    path=Path(path).resolve()
    if not path.is_file() or path.stat().st_size!={"raisin":69117,"sentiment":84188}[name] or digest(path)!=PINS[name]:
        raise ValueError(f"{name} is not the pinned public test fixture")
    return path


def execute(args,env,log_path):
    started=time.monotonic()
    print("RUN", " ".join(str(x) for x in args),flush=True)
    with log_path.open("w",encoding="utf-8") as log:
        proc=subprocess.run([str(x) for x in args],cwd=ROOT,env=env,stdout=log,
                            stderr=subprocess.STDOUT,text=True)
    elapsed=round(time.monotonic()-started,3)
    if proc.returncode:
        print(log_path.read_text(encoding="utf-8",errors="replace")[-8000:],file=sys.stderr)
        raise RuntimeError(f"failed ({proc.returncode}) after {elapsed}s; see {log_path}")
    print(f"PASS {elapsed}s · {log_path}",flush=True)
    return {"command":[str(x) for x in args],"seconds":elapsed,"status":"passed","log":log_path.name}


def browser_commands(python, node, raisin, sentiment, screens):
    return [
        [node,"--check",ROOT/"agentic_automl/web_assets/desk.js"],
        [node,"--check",ROOT/"scripts/smoke_web_desk.cjs"],
        [python,"scripts/smoke_starter_data.py",sentiment],
        [python,"scripts/smoke_collection.py",raisin],
        [node,"scripts/smoke_web_desk.cjs",python,screens,raisin,sentiment],
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",action="append",required=True,help="absolute executable of a separately installed candidate; repeat for 3.10 and 3.12")
    p.add_argument("--node",default="node");p.add_argument("--chromium",type=Path)
    p.add_argument("--raisin",type=Path);p.add_argument("--sentiment",type=Path)
    p.add_argument("--output",type=Path,help="new empty directory outside the checkout for logs")
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--cpu-only",action="store_true",help="explicit partial gate: both CPU environments")
    modes.add_argument("--browser-only",action="store_true",help="explicit partial gate: real browser on Python 3.12")
    modes.add_argument("--browser-http-only",action="store_true",help="explicit partial gate: syntax and installed fixture HTTP checks without Chromium")
    a=p.parse_args()
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    env.pop("TRIALPLOT_TEST_CHROMIUM",None)
    start=candidate()
    interpreters={}
    for entry in a.python:
        python=str(Path(entry).absolute())
        found=verify_python(python);version=found["version"]
        if version in interpreters:raise ValueError("each interpreter version must be supplied once")
        interpreters[version]=(python,found)
    partial_browser=a.browser_only or a.browser_http_only
    if set(interpreters)!=({"3.12"} if partial_browser else VERSIONS):
        raise ValueError("provide both Python 3.10 and 3.12 (or only 3.12 for explicit browser-only checks)")
    out=Path(tempfile.mkdtemp(prefix="trialplot-prepush-")) if a.output is None else a.output.resolve()
    if ROOT==out or ROOT in out.parents:raise ValueError("write verification logs outside the checkout")
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError("choose a new empty output directory")
    results=[]
    report={"candidate_sha256":start,"interpreters":{v:f for v,(_,f) in interpreters.items()},
            "cpu":"not_requested" if partial_browser else "pending","browser":"not_requested" if a.cpu_only else "pending",
            "checks":results,"complete":False}
    try:
        if not partial_browser:
            for version,(python,_) in sorted(interpreters.items()):
                for i,step in enumerate(CPU,1):
                    results.append(execute([python,*step],env,out/f"cpu-{version}-{i:02d}.log"))
            report["cpu"]="passed"
        if not a.cpu_only:
            if a.raisin is None or a.sentiment is None:raise ValueError("provide both pinned local source files")
            raisin=verify_fixture("raisin",a.raisin);sentiment=verify_fixture("sentiment",a.sentiment)
            if not a.browser_http_only:
                version=command([a.node,"-p","require('playwright/package.json').version"],env=env,capture=True).stdout.strip()
                if version!=PW_VERSION:raise ValueError("install Playwright "+PW_VERSION+" to match hosted CI")
                if a.chromium is not None:
                    if not a.chromium.is_file():raise ValueError("provide an existing Chromium executable")
                    env["TRIALPLOT_TEST_CHROMIUM"]=str(a.chromium.resolve())
            screens=out/"screens";screens.mkdir()
            python=interpreters["3.12"][0]
            steps=browser_commands(python,a.node,raisin,sentiment,screens)
            for i,step in enumerate(steps if not a.browser_http_only else steps[:-1],1):
                results.append(execute(step,env,out/f"browser-{i:02d}.log"))
            report["browser"]="http_only_no_chromium" if a.browser_http_only else "passed"
        if candidate()!=start:raise ValueError("staged candidate changed during the gate")
        report["complete"]=report["cpu"]==report["browser"]=="passed"
    finally:
        (out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print("Receipt:",out/"receipt.json",flush=True)
    print("FULL LOCAL GATE PASSED" if report["complete"] else "PARTIAL GATE ONLY; do not report a full pass.")


if __name__=="__main__":
    try:main()
    except (ValueError,RuntimeError,subprocess.CalledProcessError,OSError) as exc:
        print("Gate stopped:",exc,file=sys.stderr);sys.exit(1)

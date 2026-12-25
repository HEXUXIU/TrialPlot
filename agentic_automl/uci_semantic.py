"""Optional local semantic title discovery, not dataset approval or AutoML fitting."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from .public_data import _local
from .numeric_run import _decode_json
from .uci_discovery import read_catalog
from .semantic_backend import MODEL_SHA,DIM,INSTRUCTION,digest,private_backend,embed,top

INDEX_FILE="title-vectors.f64"
MANIFEST="title-index.json"
MAX_TITLES=1000
MAX_MANIFEST_BYTES=128*1024
THREADS=(1,2,4,8)
MAX_BACKEND_BYTES=256*1024*1024
SLOTS=8


def _pin(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("use the exact reviewed SHA-256 fingerprint")
    return value


def _catalog(folder,expected=None):
    rows,meta=read_catalog(folder)
    if not 1<=len(rows)<=MAX_TITLES:
        raise ValueError("this local semantic preview supports at most 1,000 titles; use local word search for larger catalogs")
    if expected is not None and _pin(expected)!=meta["catalog_sha256"]:
        raise ValueError("catalog changed; review the current public title directory")
    return rows,meta


def _files(backend,model,*,expected_backend=None):
    backend,model=Path(backend).resolve(),Path(model).resolve()
    if not backend.is_file() or not model.is_file():
        raise ValueError("choose existing trusted local embedding backend and model files")
    if not 1<=backend.stat().st_size<=MAX_BACKEND_BYTES:
        raise ValueError("choose a local embedding executable of at most 256 MiB")
    if model.stat().st_size!=639150592 or digest(model)!=MODEL_SHA:
        raise ValueError("choose the reviewed official Qwen3-Embedding-0.6B Q8_0 weights")
    bp=digest(backend)
    if expected_backend is not None and bp!=expected_backend:
        raise ValueError("local embedding backend changed; build a new reviewed index")
    return backend,model,bp


def _matrix(rows,raw):
    if len(raw)!=len(rows)*DIM*8:
        raise ValueError("title vector file size differs from the reviewed catalog")
    m=np.frombuffer(raw,dtype="<f8").reshape(len(rows),DIM)
    if not np.isfinite(m).all() or not np.allclose(np.linalg.norm(m,axis=1),1,rtol=0,atol=1e-12):
        raise ValueError("title index contains nonfinite or non-unit vectors")
    return m


def _manifest(rows,meta,raw,backend_sha,threads):
    if type(threads) is not int or threads not in THREADS:
        raise ValueError("choose 1, 2, 4 or 8 local CPU threads")
    return dict(state="uci_title_index_not_reviewed",catalog_sha256=meta["catalog_sha256"],
                model_sha256=MODEL_SHA,backend_sha256=_pin(backend_sha),threads=threads,slots=SLOTS,
                vector_file=INDEX_FILE,vector_dtype="<f8",vector_bytes=len(raw),
                vector_sha256=hashlib.sha256(raw).hexdigest(),dimension=DIM,title_count=len(rows),
                ordered_ids=[r["id"] for r in rows],dataset_records_downloaded=False,
                training_started=False,owner_review_required=True)


def _save(output,rows,meta,matrix,backend_sha,threads):
    from .core import new_run
    if matrix.shape!=(len(rows),DIM):
        raise ValueError("local backend returned an unexpected title matrix shape")
    raw=matrix.astype("<f8",copy=False).tobytes()
    _matrix(rows,raw)
    record=_manifest(rows,meta,raw,backend_sha,threads)
    manifest=(json.dumps(record,sort_keys=True,indent=2)+"\n").encode("utf-8")
    with new_run(output) as tmp:
        (tmp/INDEX_FILE).write_bytes(raw)
        (tmp/MANIFEST).write_bytes(manifest)
    return {**record,"index_manifest_sha256":hashlib.sha256(manifest).hexdigest()}


def _load(folder,rows,meta,expected_manifest):
    saved=_local(folder/MANIFEST,MAX_MANIFEST_BYTES)
    pin=hashlib.sha256(saved).hexdigest()
    if pin!=_pin(expected_manifest):
        raise ValueError("title index manifest changed; review a new index before searching")
    m=_decode_json(saved,max_bytes=MAX_MANIFEST_BYTES)
    if m.get("catalog_sha256")!=meta["catalog_sha256"]:
        raise ValueError("title index belongs to a different public catalog snapshot")
    raw=_local(folder/INDEX_FILE,len(rows)*DIM*8)
    expected=_manifest(rows,meta,raw,m.get("backend_sha256"),m.get("threads"))
    if json.dumps(m,sort_keys=True)!=json.dumps(expected,sort_keys=True):
        raise ValueError("title index vector bytes or manifest fields differ from the reviewed index")
    return _matrix(rows,raw),{**expected,"index_manifest_sha256":pin}


def build_index(catalog,output,backend,model,*,expected_catalog_sha256,trust_local_backend=False,threads=2):
    if trust_local_backend is not True:
        raise ValueError("explicitly choose trusted local embedding software")
    if type(threads) is not int or threads not in THREADS:
        raise ValueError("choose 1, 2, 4 or 8 local CPU threads")
    from .core import validate_new_run_path
    catalog,output=Path(catalog).resolve(),Path(output).absolute()
    if output.resolve()==catalog or catalog in output.resolve().parents:
        raise ValueError("choose a new index folder separate from the saved public catalog")
    validate_new_run_path(output)
    rows,meta=_catalog(catalog,_pin(expected_catalog_sha256))
    start=time.monotonic()
    backend,model,bp=_files(backend,model)
    with private_backend(backend,model,slots=SLOTS,threads=threads) as (port,key,proc,startup):
        t=time.monotonic()
        matrix=embed(port,key,[r["name"] for r in rows])
        index_seconds=time.monotonic()-t
    # Check the same local catalog before committing new files.
    _,again=_catalog(catalog,meta["catalog_sha256"])
    if again!=meta or proc.poll() is None:
        raise ValueError("local index operation did not finish with the same reviewed catalog")
    result=_save(output,rows,meta,matrix,bp,threads)
    return {**result,"model_startup_seconds":startup,"title_embedding_seconds":index_seconds,
            "total_seconds":time.monotonic()-start,"backend_stopped":True,
            "note":"Title preprocessing only; the index contains no original research idea, dataset records or training result."}


def check_index(catalog,index,*,expected_index_manifest_sha256):
    rows,meta=_catalog(Path(catalog))
    _,m=_load(Path(index),rows,meta,expected_index_manifest_sha256)
    return {**m,"state":"uci_title_index_verified_not_reviewed","model_attempted":False,
            "note":"Exact reviewed manifest, catalog and normalized vector bytes match. This does not authenticate their creator or verify scientific suitability."}


def search_index(catalog,index,backend,model,goal,*,expected_index_manifest_sha256,
                 trust_local_backend=False,limit=5):
    if trust_local_backend is not True:
        raise ValueError("explicitly choose trusted local embedding software")
    if (not isinstance(goal,str) or not goal.strip() or "\x00" in goal or len(goal.encode("utf-8"))>512):
        raise ValueError("choose an exact nonblank excerpt of the original idea, at most 512 UTF-8 bytes")
    if type(limit) is not int or not 1<=limit<=20:
        raise ValueError("choose 1–20 possible source titles")
    start=time.monotonic()
    rows,meta=_catalog(Path(catalog))
    matrix,m=_load(Path(index),rows,meta,expected_index_manifest_sha256)
    backend,model,bp=_files(backend,model,expected_backend=m["backend_sha256"])
    verification_seconds=time.monotonic()-start
    with private_backend(backend,model,slots=SLOTS,threads=m["threads"]) as (port,key,proc,startup):
        t=time.monotonic();query=embed(port,key,[INSTRUCTION+goal])[0];query_seconds=time.monotonic()-t
        t=time.monotonic();results=top(matrix,query,rows,limit);rank_seconds=time.monotonic()-t
    if proc.poll() is None:
        raise ValueError("local embedding backend did not finish")
    return dict(state="possible_public_title_leads_not_reviewed",goal=goal,
                catalog_sha256=meta["catalog_sha256"],index_manifest_sha256=m["index_manifest_sha256"],
                vector_sha256=m["vector_sha256"],model_sha256=MODEL_SHA,backend_sha256=bp,
                results=[{**v,"repository_page":f"https://archive.ics.uci.edu/dataset/{v['id']}"} for v in results],
                query_sha256=hashlib.sha256(query.astype("<f8",copy=False).tobytes()).hexdigest(),
                owner_review_required=True,dataset_records_downloaded=False,training_started=False,backend_stopped=True,
                verification_seconds=verification_seconds,model_startup_seconds=startup,query_seconds=query_seconds,
                ranking_seconds=rank_seconds,total_seconds=time.monotonic()-start,
                note="Possible title leads only, even for unclear ideas. Similarity is not confidence or suitability. Nothing selected, downloaded or trained. Review input, answer, evaluation and license separately.")

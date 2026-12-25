"""Trusted local embedding backend shared by optional discovery and development probes.

Bound to authenticated loopback only, offline mode, no UI/tool proxy. Native
software must be explicitly trusted by the caller; this is not an OS sandbox.
"""
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import secrets
import subprocess
import tempfile
import time
import numpy as np

MODEL_SHA="06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
DIM=1024
INSTRUCTION="Instruct: Given a research idea, retrieve relevant scientific dataset titles\nQuery: "
BATCH=32

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def request(port,key,endpoint,body=None):
    con=http.client.HTTPConnection("127.0.0.1",port,timeout=120)
    try:
        headers={"Authorization":"Bearer "+key}
        if body is not None:
            headers["Content-Type"]="application/json"
        con.request("GET" if body is None else "POST",endpoint,
                    body=None if body is None else json.dumps(body,ensure_ascii=False).encode("utf-8"),
                    headers=headers)
        r=con.getresponse()
        raw=r.read(2*1024*1024+1)
        if r.status!=200 or len(raw)>2*1024*1024:
            raise ValueError(f"local embedding backend failed, HTTP {r.status}")
        return json.loads(raw)
    except (OSError,http.client.HTTPException,UnicodeError,json.JSONDecodeError,RecursionError):
        raise ValueError("local embedding backend did not return a usable response") from None
    finally:
        con.close()


def parse_vectors(response,n):
    if not isinstance(response,dict) or not isinstance(response.get("data"),list) or len(response["data"])!=n:
        raise ValueError("embedding batch count differs")
    result=[None]*n
    for row in response["data"]:
        if not isinstance(row,dict) or type(row.get("index")) is not int:
            raise ValueError("embedding index invalid")
        i=row["index"]
        if not 0<=i<n or result[i] is not None:
            raise ValueError("embedding indices overlap or out of range")
        v=row.get("embedding")
        if not isinstance(v,list) or len(v)!=DIM or any(type(x) not in (int,float) for x in v):
            raise ValueError("embedding shape or value type differs")
        result[i]=v
    try:
        matrix=np.asarray(result,dtype=np.float64)
        norms=np.linalg.norm(matrix,axis=1)
    except (OverflowError,TypeError,ValueError):
        raise ValueError("embedding numeric value is invalid") from None
    if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or (norms<=0).any():
        raise ValueError("nonfinite or zero embedding")
    return matrix/norms[:,None]


def embed(port,key,texts):
    parts=[]
    for i in range(0,len(texts),BATCH):
        values=texts[i:i+BATCH]
        r=request(port,key,"/v1/embeddings",{"model":"local","input":values,"encoding_format":"float"})
        parts.append(parse_vectors(r,len(values)))
    return np.concatenate(parts,axis=0)


def top(matrix,query,rows,limit=5):
    scores=matrix@query
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite retrieval similarity")
    order=sorted(range(len(rows)),key=lambda i:(-float(scores[i]),rows[i]["id"]))[:limit]
    return [dict(id=rows[i]["id"],name=rows[i]["name"],cosine=float(scores[i])) for i in order]


@contextmanager
def private_backend(backend,model,*,slots=8,threads=8):
    if type(slots) is not int or slots not in (8,32):
        raise ValueError("choose measured local embedding slot count")
    if type(threads) is not int or threads not in (1,2,4,8):
        raise ValueError("choose tested local CPU thread count")
    with tempfile.TemporaryDirectory(prefix="tp-uci-embed-") as td:
        root=Path(td)
        key=secrets.token_urlsafe(32)
        keyfile=root/"local-key.txt"
        keyfile.write_text(key+"\n")
        keyfile.chmod(0o600)
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as reserve:
            reserve.bind(("127.0.0.1",0))
            port=reserve.getsockname()[1]
        env={"PATH":os.defpath,"HOME":td,"LD_LIBRARY_PATH":str(backend.parent),"LC_ALL":"C.UTF-8"}
        args=[str(backend),"--model",str(model),"--offline","--embeddings","--pooling","last",
              "--host","127.0.0.1","--port",str(port),"--api-key-file",str(keyfile),
              "--cors-origins","localhost","--no-cors-credentials","--no-webui","--no-ui-mcp-proxy",
              "--threads",str(threads),"--threads-batch",str(threads),"--ctx-size",str(1024*slots),"--parallel",str(slots),
              "--batch-size","1024","--ubatch-size","1024"]
        with (root/"backend.log").open("wb") as log:
            started=time.monotonic()
            proc=subprocess.Popen(args,env=env,cwd=td,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            try:
                deadline=time.monotonic()+60
                while True:
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise ValueError("private local embedding backend did not start; check the local model and backend compatibility")
                    try:
                        health=request(port,key,"/health")
                        if isinstance(health,dict) and health.get("status")=="ok":
                            break
                    except (OSError,ValueError):
                        pass
                    time.sleep(.2)
                yield port,key,proc,time.monotonic()-started
            finally:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()

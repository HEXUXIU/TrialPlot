"""Bounded public UCI metadata discovery; never retrieve records or train.

Network calls are explicit and restricted to a fixed catalog endpoint or
an explicitly chosen numeric dataset ID. Search terms remain local.
"""
import json
import re
import unicodedata
from .public_data import _download, _local, _digest
from .numeric_run import _decode_json

CATALOG_URL="https://archive.ics.uci.edu/api/datasets/list"
DETAIL_URL="https://archive.ics.uci.edu/api/dataset?id="
MAX_CATALOG_BYTES=512*1024
MAX_DETAIL_BYTES=2*1024*1024
MAX_ITEMS=10000
MAX_VARIABLES=2000


def _text(v,limit,*,optional=False):
    if optional and (v is None or isinstance(v,str) and not v.strip()):
        return None
    if (not isinstance(v,str) or not v.strip() or len(v.encode("utf-8"))>limit
            or any(ord(c)<32 or ord(c)==127 for c in v)):
        raise ValueError("unexpected public metadata text")
    return v


def _id(v):
    if type(v) is not int or not 1<=v<=10_000_000:
        raise ValueError("expected a positive UCI numeric dataset ID")
    return v


def _response(raw,max_bytes,expected):
    v=_decode_json(raw,max_bytes=max_bytes)
    if type(v.get("status")) is not int or v["status"]!=200 or not isinstance(v.get("data"),expected):
        raise ValueError("unexpected UCI metadata response")
    return v["data"]


def parse_catalog(raw):
    rows=_response(raw,MAX_CATALOG_BYTES,list)
    if not 1<=len(rows)<=MAX_ITEMS:
        raise ValueError("unexpected UCI metadata catalog size")
    seen=set();result=[]
    for r in rows:
        if not isinstance(r,dict):
            raise ValueError("unexpected catalog entry")
        i=_id(r.get("id"));name=_text(r.get("name"),512)
        if i in seen:
            raise ValueError("UCI catalog repeats a dataset ID")
        seen.add(i)
        result.append(dict(id=i,name=name))
    return result


def fetch_catalog(output,*,allow_public_metadata=False,download=_download):
    if allow_public_metadata is not True:
        raise ValueError("choose to retrieve the public UCI catalog first")
    from .core import validate_new_run_path,new_run
    validate_new_run_path(output)
    raw=download(CATALOG_URL,MAX_CATALOG_BYTES)
    rows=parse_catalog(raw)
    manifest=dict(state="uci_metadata_catalog",catalog_url=CATALOG_URL,
                  catalog_sha256=_digest(raw),entries=len(rows),
                  dataset_records_downloaded=False,training_started=False)
    with new_run(output) as tmp:
        (tmp/"catalog.json").write_bytes(raw)
        (tmp/"catalog-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest


def read_catalog(folder):
    raw=_local(folder/"catalog.json",MAX_CATALOG_BYTES)
    rows=parse_catalog(raw)
    manifest=_decode_json(_local(folder/"catalog-manifest.json",65536))
    rebuilt=dict(state="uci_metadata_catalog",catalog_url=CATALOG_URL,
                 catalog_sha256=_digest(raw),entries=len(rows),
                 dataset_records_downloaded=False,training_started=False)
    if json.dumps(manifest,sort_keys=True)!=json.dumps(rebuilt,sort_keys=True):
        raise ValueError("UCI catalog snapshot changed; review or retrieve a new catalog")
    return rows,rebuilt


def _tokens(text):
    text=unicodedata.normalize("NFKC",text)
    text=re.sub(r"([A-Z])([A-Z][a-z])",r"\1 \2",text)
    text=re.sub(r"([a-z0-9])([A-Z])",r"\1 \2",text)
    return tuple(re.findall(r"[^\W_]+",text.casefold(),flags=re.UNICODE))


def search_catalog(folder,query,*,limit=10):
    if not isinstance(query,str) or not query.strip() or len(query.encode("utf-8"))>256:
        raise ValueError("choose short dataset-name search terms, at most 256 UTF-8 bytes")
    terms=_tokens(query)
    if not 1<=len(terms)<=8 or type(limit) is not int or not 1<=limit<=20:
        raise ValueError("choose 1–8 search terms and 1–20 results")
    rows,manifest=read_catalog(folder)
    ranked=[]
    wanted=set(terms)
    for r in rows:
        tokens=_tokens(r["name"])
        if wanted.issubset(tokens):
            ranked.append((tokens!=terms,len(tokens),r["id"],r))
    ranked.sort()
    return dict(state="uci_name_matches_not_reviewed",catalog_sha256=manifest["catalog_sha256"],
                query_sha256=_digest(query.encode("utf-8")),catalog_entries=len(rows),total_matches=len(ranked),
                results=[dict(**x[3],repository_page=f"https://archive.ics.uci.edu/dataset/{x[3]['id']}") for x in ranked[:limit]],
                dataset_records_downloaded=False,training_started=False,owner_review_required=True,
                note="Exact local dataset-name word matches only; suitability, license, variables and independent evaluation still require review. No search terms sent externally.")


def _count(v):
    if v is None:
        return None
    if type(v) is not int or v<0:
        raise ValueError("unexpected public metadata count")
    return v


def inspect_metadata(folder,dataset_id,*,expected_catalog_sha256,allow_public_metadata=False,download=_download):
    if allow_public_metadata is not True:
        raise ValueError("choose to retrieve metadata for this public dataset")
    i=_id(dataset_id)
    rows,manifest=read_catalog(folder)
    if expected_catalog_sha256!=manifest["catalog_sha256"]:
        raise ValueError("UCI catalog changed; review current search results")
    selected=next((r for r in rows if r["id"]==i),None)
    if selected is None:
        raise ValueError("choose a dataset ID present in the reviewed UCI catalog")
    raw=download(DETAIL_URL+str(i),MAX_DETAIL_BYTES)
    d=_response(raw,MAX_DETAIL_BYTES,dict)
    if _id(d.get("uci_id"))!=i or _text(d.get("name"),512)!=selected["name"]:
        raise ValueError("public metadata identity differs from the reviewed catalog")
    variables=d.get("variables")
    if variables is not None and (not isinstance(variables,list) or len(variables)>MAX_VARIABLES):
        raise ValueError("unexpected public variable metadata")
    parsed=[]
    for v in variables or []:
        if not isinstance(v,dict):
            raise ValueError("unexpected public variable entry")
        parsed.append(dict(name=_text(v.get("name"),512),
                           role=_text(v.get("role"),128,optional=True),
                           type=_text(v.get("type"),128,optional=True),
                           units=_text(v.get("units"),128,optional=True),
                           description=_text(v.get("description"),1024,optional=True)))
    tasks=d.get("tasks")
    if tasks is not None and (not isinstance(tasks,list) or len(tasks)>64):
        raise ValueError("unexpected public task metadata")
    task_names=[_text(v,128) for v in (tasks or [])]
    return dict(state="uci_metadata_for_review",catalog_sha256=manifest["catalog_sha256"],
                metadata_sha256=_digest(raw),id=i,name=selected["name"],
                repository_page=f"https://archive.ics.uci.edu/dataset/{i}",
                reported_instances=_count(d.get("num_instances")),reported_features=_count(d.get("num_features")),
                reported_tasks=task_names,reported_variables=parsed,variable_metadata_present=bool(parsed),
                license_verified=False,dataset_records_downloaded=False,training_started=False,
                owner_review_required=True,
                note="Provider-reported metadata, not a verified data snapshot. No raw data URL, record download, license approval or suitability claim. Review the source page and intended answer separately.")

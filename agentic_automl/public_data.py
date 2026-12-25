"""Small reviewed public-source registry. No search, upload, or model fitting."""
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import os
from pathlib import Path
import stat
from urllib.request import Request, HTTPRedirectHandler, build_opener
from urllib.error import URLError
from zipfile import ZipFile, BadZipFile

from .bounded_io import read_bounded

RAISIN_FEATURES=("Area","MajorAxisLength","MinorAxisLength","Eccentricity","ConvexArea","Extent","Perimeter")
SLUMP_FEATURES=("Cement","Slag","Fly ash","Water","SP","Coarse Aggr.","Fine Aggr.")
SLUMP_TARGETS=("SLUMP(cm)","FLOW(cm)","Compressive Strength (28-day)(Mpa)")
SOURCES={
 "raisin":dict(name="UCI Raisin",url="https://archive.ics.uci.edu/static/public/850/data.csv",
               source_sha256="175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab",
               bytes=69117,rows=900,features=RAISIN_FEATURES,targets={"Class":"category"},
               citation="Çinar, İ., Koklu, M., & Tasdemir, S. (2020). Raisin [Dataset]. UCI Machine Learning Repository.",
               doi="https://doi.org/10.24432/C5660T",
               limitations="Seven measured shape features, not raw photos. Rows are grouped by class; row order is not an input. No independent orchard, harvest, or camera identifiers are available."),
 "concrete-slump":dict(name="UCI Concrete Slump Test",url="https://archive.ics.uci.edu/static/public/182/concrete+slump+test.zip",
               source_sha256="68d6a6813261bf8ecf79d8d7cc82b665bd5e9e6800c7705a16e671688c78e491",
               bytes=3504,rows=103,features=SLUMP_FEATURES,
               targets={SLUMP_TARGETS[0]:"cm",SLUMP_TARGETS[1]:"cm",SLUMP_TARGETS[2]:"MPa"},
               citation="Yeh, I. (2007). Concrete Slump Test [Dataset]. UCI Machine Learning Repository.",
               doi="https://doi.org/10.24432/C5FG7D",
               limitations="Small historical material measurements; seven mixture inputs in kg/m³. Other measured outcomes and record number are excluded. Source describes 78 initial and 25 later records, without explicit batch IDs in the table. No structural design or independent field-validation claim.")
}


def _digest(raw):return hashlib.sha256(raw).hexdigest()


def candidate(source,target):
    if source not in SOURCES or target not in SOURCES[source]["targets"]:
        raise ValueError("choose an exact listed public source and answer")
    s=SOURCES[source]
    item=dict(source=source,name=s["name"],url=s["url"],source_sha256=s["source_sha256"],
              source_bytes=s["bytes"],rows=s["rows"],input_columns=list(s["features"]),
              answer_column=target,answer_unit=s["targets"][target],
              kind="table-classification" if source=="raisin" else "numeric-prediction",
              excluded_columns=[] if source=="raisin" else ["No",*[t for t in SLUMP_TARGETS if t!=target]],
              license="CC BY 4.0",citation=s["citation"],doi=s["doi"],limitations=s["limitations"])
    item["candidate_sha256"]=_digest(json.dumps(item,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())
    return item


def public_candidates():
    return dict(state="public_candidates_not_downloaded",candidates=[candidate(s,t) for s,v in SOURCES.items() for t in v["targets"]],
                downloaded=False,training_started=False,owner_review_required=True)


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None


def _download(url,limit):
    req=Request(url,headers={"User-Agent":"TrialPlot/0.4 public-data"})
    try:
        with build_opener(_NoRedirects()).open(req,timeout=20) as r:
            return read_bounded(r,limit,"public source exceeds its reviewed size")
    except (OSError,URLError):
        raise ValueError("could not retrieve the exact reviewed public source; no alternate source was selected") from None


def _local(path,limit):
    try:
        fd=os.open(path,os.O_RDONLY|getattr(os,"O_NONBLOCK",0))
        with os.fdopen(fd,"rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError("choose a regular local source file")
            return read_bounded(f,limit,"local source exceeds its reviewed size")
    except OSError:
        raise ValueError("could not read the chosen source file") from None


def _convert(source,target,raw):
    item=candidate(source,target)
    if len(raw)!=item["source_bytes"] or _digest(raw)!=item["source_sha256"]:
        raise ValueError("public source bytes differ from the reviewed snapshot")
    if source=="raisin":
        body=raw
        expected=[*RAISIN_FEATURES,"Class"]
    else:
        try:
            with ZipFile(io.BytesIO(raw)) as z:
                info=z.getinfo("slump_test.data")
                if info.file_size!=4758:
                    raise ValueError("unexpected source member size")
                with z.open(info) as f:body=read_bounded(f,4758,"source member exceeds its reviewed size")
        except (BadZipFile,KeyError,RuntimeError):
            raise ValueError("could not read the reviewed archive member") from None
        expected=["No",*SLUMP_FEATURES,*SLUMP_TARGETS]
    try:
        header,*rows=csv.reader(io.StringIO(body.decode("utf-8"),newline=""),strict=True)
    except (UnicodeError,csv.Error,ValueError):
        raise ValueError("reviewed source does not contain the expected CSV") from None
    if header!=expected or len(rows)!=item["rows"] or any(len(r)!=len(header) for r in rows):
        raise ValueError("reviewed source schema or row count differs")
    indices=[header.index(k) for k in item["input_columns"]]
    target_idx=header.index(target)
    out=io.StringIO(newline="")
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow([*item["input_columns"],target])
    seen=set()
    for r in rows:
        predictors=[r[i] for i in indices]
        try:
            vals=tuple(Decimal(v) for v in predictors)
            if not all(v.is_finite() for v in vals) or vals in seen:
                raise ValueError("nonfinite or repeated predictors in reviewed source")
            if source=="raisin":
                if r[target_idx] not in ("Kecimen","Besni"):
                    raise ValueError("unexpected category in reviewed source")
            elif not Decimal(r[target_idx]).is_finite():
                raise ValueError("nonfinite answer in reviewed source")
        except InvalidOperation:
            raise ValueError("non-numerical measurement in reviewed source") from None
        seen.add(vals)
        writer.writerow([*predictors,r[target_idx]])
    return out.getvalue().encode("utf-8")


def prepare_public_data(source,target,output,*,confirmed_candidate_sha256,allow_public_data=False,source_file=None,download=_download):
    item=candidate(source,target)
    if confirmed_candidate_sha256!=item["candidate_sha256"]:
        raise ValueError("candidate changed; review the exact source and answer before preparing data")
    if type(allow_public_data) is not bool or allow_public_data==(source_file is not None):
        raise ValueError("choose either explicit public download or a matching local source file")
    # Reuse the existing output-path contract; no overwrite and no training.
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    raw=download(item["url"],item["source_bytes"]) if allow_public_data else _local(source_file,item["source_bytes"])
    table=_convert(source,target,raw)
    receipt=dict(state="public_data_prepared",candidate=item,
                 acquisition="public_download" if allow_public_data else "verified_local_snapshot",
                 csv_file="data.csv",csv_sha256=_digest(table),training_started=False,
                 owner_review_required=True,
                 note="Only the listed inputs and one selected answer are present; no model, split, or approval to train.")
    with new_run(output) as tmp:
        (tmp/"data.csv").write_bytes(table)
        (tmp/"source-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return receipt

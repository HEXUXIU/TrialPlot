"""Small reviewed public-source registry. No search, upload, or model fitting."""
from contextlib import nullcontext
import csv
from decimal import Decimal, InvalidOperation
from datetime import datetime,timedelta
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
ENERGY_FEATURES=("relative_compactness","surface_area","wall_area","roof_area","overall_height",
                 "orientation","glazing_area","glazing_area_distribution")
ENERGY_TARGETS=("heating_load","cooling_load")
ENERGY_GROUP="building_shape"
YACHT_FEATURES=("longitudinal_center_of_buoyancy","prismatic_coefficient","length_displacement_ratio",
                "beam_draught_ratio","length_beam_ratio","froude_number")
YACHT_TARGET="residuary_resistance_per_displacement"
YACHT_GROUP="hull_form"
YACHT_MEMBER="yacht_hydrodynamics.data"
YACHT_MEMBER_BYTES=11487
BIKE_TIME="time_label"
BIKE_TARGET="rented_bike_count"
BIKE_MEMBER="SeoulBikeData.csv"
BIKE_MEMBER_BYTES=604166
BIKE_RAW_COLUMNS=("Date","Rented Bike Count","Hour","Temperature(°C)","Humidity(%)","Wind speed (m/s)",
                  "Visibility (10m)","Dew point temperature(°C)","Solar Radiation (MJ/m2)","Rainfall(mm)",
                  "Snowfall (cm)","Seasons","Holiday","Functioning Day")
ENERGY_RAW_COLUMNS=tuple(f"X{i}" for i in range(1,9))+("Y1","Y2")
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
               limitations="Small historical material measurements; seven mixture inputs in kg/m³. Other measured outcomes and record number are excluded. Source describes 78 initial and 25 later records, without explicit batch IDs in the table. No structural design or independent field-validation claim."),
 "building-energy":dict(name="UCI Energy Efficiency",url="https://archive.ics.uci.edu/static/public/242/data.csv",
               source_sha256="db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f",
               bytes=39946,rows=768,features=ENERGY_FEATURES,
               targets={t:"source scale (unit not listed in UCI variable table)" for t in ENERGY_TARGETS},
               citation="Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository.",
               doi="https://doi.org/10.24432/C51307",
               limitations="Ecotect simulations of 12 base building shapes with 64 settings each, not measured buildings or energy bills. Hold out entire base-shape groups derived from X1–X5. The source does not establish real-world, weather, site, or code-compliance validity. Numeric orientation and glazing-distribution codes are the source representation."),
 "yacht-resistance":dict(name="UCI Yacht Hydrodynamics",url="https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip",
               source_sha256="aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac",
               bytes=11633,rows=308,features=YACHT_FEATURES,targets={YACHT_TARGET:"dimensionless"},
               citation="Gerritsma, J., Onnink, R., & Versluis, A. (1981). Yacht Hydrodynamics [Dataset]. UCI Machine Learning Repository.",
               doi="https://doi.org/10.24432/C5XG7R",
               limitations="Historical sailing-yacht measurements: 22 related hull forms, 14 speed settings per hull. Hold out whole hull-form groups derived from the first five geometry coefficients. No independent hull family, new sea conditions, full resistance, safety or real-world design validation."),
 "seoul-bike-hours":dict(name="UCI Seoul Bike Sharing Demand",url="https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip",
               source_sha256="139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
               bytes=604298,rows=8760,features=(BIKE_TIME,),targets={BIKE_TARGET:"bikes rented per observed hour"},
               citation="Easwaramoorthy, S. (2020). Seoul Bike Sharing Demand [Dataset]. UCI Machine Learning Repository.",
               doi="https://doi.org/10.24432/C5F62R",
               limitations="Historical Seoul hourly rental counts (2017-12-01 to 2018-11-30), not unmet demand or a future forecast. Local civil time labels; only calendar and explicitly agreed earlier observed counts are inputs. Other measured weather, holiday and operating-day columns are excluded; actual zero/closed-hour counts are retained. One-step rolling review requires earlier observed counts to be available, not fixed multi-hour/day forecasting or independent city validation.")
}


def _digest(raw):return hashlib.sha256(raw).hexdigest()


def candidate(source,target):
    if source not in SOURCES or target not in SOURCES[source]["targets"]:
        raise ValueError("choose an exact listed public source and answer")
    s=SOURCES[source]
    item=dict(source=source,name=s["name"],url=s["url"],source_sha256=s["source_sha256"],
              source_bytes=s["bytes"],rows=s["rows"],input_columns=list(s["features"]),
              answer_column=target,answer_unit=s["targets"][target],
              kind="table-classification" if source=="raisin" else "rolling-forecast" if source=="seoul-bike-hours" else "numeric-prediction",
              excluded_columns=(list(BIKE_RAW_COLUMNS[3:]) if source=="seoul-bike-hours" else
                                [] if source in ("raisin","yacht-resistance") else
                                ["No",*[t for t in SLUMP_TARGETS if t!=target]] if source=="concrete-slump" else
                                [t for t in ENERGY_TARGETS if t!=target]),
              license="CC BY 4.0",citation=s["citation"],doi=s["doi"],limitations=s["limitations"])
    if source=="building-energy":
        item.update(group_column=ENERGY_GROUP,group_count=12,
                    group_definition="Exact tuple of X1–X5, sorted numerically; group label is not a model input.",
                    source_column_map=dict(zip((*ENERGY_FEATURES,*ENERGY_TARGETS),ENERGY_RAW_COLUMNS)))
    if source=="yacht-resistance":
        item.update(group_column=YACHT_GROUP,group_count=22,
                    group_definition="Exact tuple of the first five geometry coefficients, sorted numerically; group label is not a model input.")
    if source=="seoul-bike-hours":
        item.update(time_column=BIKE_TIME,time_basis="local-label",step_minutes=60,
                    source_column_map={BIKE_TIME:["Date","Hour"],BIKE_TARGET:"Rented Bike Count"},
                    forecast_scope="Calendar and chosen exact earlier observed counts only. No other measurements or future values.")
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


def _seoul_hours(raw,item):
    try:
        with ZipFile(io.BytesIO(raw)) as z:
            info=z.getinfo(BIKE_MEMBER)
            if info.file_size!=BIKE_MEMBER_BYTES or sum(x.filename==BIKE_MEMBER for x in z.infolist())!=1:
                raise ValueError("unexpected source member size or identity")
            with z.open(info) as f:
                body=read_bounded(f,BIKE_MEMBER_BYTES,"source member exceeds its reviewed size")
        header,*rows=csv.reader(io.StringIO(body.decode("cp1252"),newline=""),strict=True)
    except (BadZipFile,KeyError,RuntimeError,UnicodeError,csv.Error):
        raise ValueError("could not read the reviewed Seoul hourly table") from None
    if header!=list(BIKE_RAW_COLUMNS) or len(rows)!=item["rows"] or any(len(r)!=len(header) for r in rows):
        raise ValueError("reviewed Seoul hourly schema or row count differs")
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\n");w.writerow([BIKE_TIME,BIKE_TARGET])
    previous=None
    for row in rows:
        try:
            date=datetime.strptime(row[0],"%d/%m/%Y")
            if date.strftime("%d/%m/%Y")!=row[0] or not row[1].isascii() or not row[1].isdigit() or not row[2].isascii() or not row[2].isdigit():
                raise ValueError("invalid date, hour or rental count")
            hour=int(row[2]);count=int(row[1])
            stamp=date.replace(hour=hour)
        except (ValueError,OverflowError):
            raise ValueError("invalid date, hour or rental count in reviewed Seoul series") from None
        if previous is not None and stamp!=previous+timedelta(hours=1):
            raise ValueError("reviewed Seoul hourly series has a gap, repeat or out-of-order record")
        if previous is None and stamp!=datetime(2017,12,1):
            raise ValueError("reviewed Seoul hourly start differs")
        previous=stamp
        w.writerow([stamp.isoformat(timespec="minutes"),count])
    if previous!=datetime(2018,11,30,23):
        raise ValueError("reviewed Seoul hourly end differs")
    return out.getvalue().encode("utf-8")


def _convert(source,target,raw):
    item=candidate(source,target)
    if len(raw)!=item["source_bytes"] or _digest(raw)!=item["source_sha256"]:
        raise ValueError("public source bytes differ from the reviewed snapshot")
    if source=="seoul-bike-hours":
        return _seoul_hours(raw,item)
    if source=="raisin":
        body=raw
        expected=[*RAISIN_FEATURES,"Class"]
    elif source=="building-energy":
        body=raw
        expected=list(ENERGY_RAW_COLUMNS)
    else:
        member,member_bytes=(YACHT_MEMBER,YACHT_MEMBER_BYTES) if source=="yacht-resistance" else ("slump_test.data",4758)
        try:
            with ZipFile(io.BytesIO(raw)) as z:
                info=z.getinfo(member)
                if info.file_size!=member_bytes or sum(x.filename==member for x in z.infolist())!=1:
                    raise ValueError("unexpected source member size or identity")
                with z.open(info) as f:body=read_bounded(f,member_bytes,"source member exceeds its reviewed size")
        except (BadZipFile,KeyError,RuntimeError):
            raise ValueError("could not read the reviewed archive member") from None
        expected=[*YACHT_FEATURES,YACHT_TARGET] if source=="yacht-resistance" else ["No",*SLUMP_FEATURES,*SLUMP_TARGETS]
    try:
        if source=="yacht-resistance":
            header=expected
            rows=[line.split() for line in body.decode("ascii").splitlines() if line.strip()]
        else:
            header,*rows=csv.reader(io.StringIO(body.decode("utf-8"),newline=""),strict=True)
    except (UnicodeError,csv.Error,ValueError):
        raise ValueError("reviewed source does not contain the expected CSV") from None
    if header!=expected or len(rows)!=item["rows"] or any(len(r)!=len(header) for r in rows):
        raise ValueError("reviewed source schema or row count differs")
    source_map=item.get("source_column_map",{})
    indices=[header.index(source_map.get(k,k)) for k in item["input_columns"]]
    target_idx=header.index(source_map.get(target,target))
    groups={}
    if item.get("group_column"):
        from collections import Counter
        try:
            geometry=[tuple(Decimal(v) for v in r[:5]) for r in rows]
            if not all(v.is_finite() for key in geometry for v in key):
                raise ValueError("nonfinite group geometry")
        except InvalidOperation:
            raise ValueError("non-numerical group geometry") from None
        counts=Counter(geometry)
        expected_count,repeats,prefix=(12,64,"shape") if source=="building-energy" else (22,14,"hull")
        if len(counts)!=expected_count or set(counts.values())!={repeats}:
            raise ValueError("reviewed building-shape groups differ" if source=="building-energy" else "reviewed hull-form groups differ")
        if source=="yacht-resistance":
            grids={key:set() for key in counts}
            try:
                for key,row in zip(geometry,rows):
                    v=Decimal(row[5])
                    if not v.is_finite():
                        raise ValueError("nonfinite hull speed setting")
                    grids[key].add(v)
            except InvalidOperation:
                raise ValueError("non-numerical hull speed setting") from None
            if len({frozenset(g) for g in grids.values()})!=1 or any(len(g)!=14 for g in grids.values()):
                raise ValueError("reviewed hull speed grids differ")
        groups={key:f"{prefix}-{i:02}" for i,key in enumerate(sorted(counts),1)}
    out=io.StringIO(newline="")
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow([*item["input_columns"],target,*([item["group_column"]] if groups else [])])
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
        writer.writerow([*predictors,r[target_idx],*([groups[vals[:5]]] if groups else [])])
    return out.getvalue().encode("utf-8")


def prepare_public_data(source,target,output,*,confirmed_candidate_sha256,allow_public_data=False,source_file=None,download=_download,review_raw=None,publish_guard=nullcontext):
    item=candidate(source,target)
    if confirmed_candidate_sha256!=item["candidate_sha256"]:
        raise ValueError("candidate changed; review the exact source and answer before preparing data")
    if type(allow_public_data) is not bool or allow_public_data==(source_file is not None):
        raise ValueError("choose either explicit public download or a matching local source file")
    if review_raw is not None:
        from .source_review import verified_source_review
        review=verified_source_review(review_raw,require_ready=True)
        if review["source_candidate"]!=item:
            raise ValueError("source discussion and selected candidate differ")
    # Reuse the existing output-path contract; no overwrite and no training.
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    raw=download(item["url"],item["source_bytes"]) if allow_public_data else _local(source_file,item["source_bytes"])
    table=_convert(source,target,raw)
    receipt=dict(state="public_data_prepared",candidate=item,
                 acquisition="public_download" if allow_public_data else "verified_local_snapshot",
                 csv_file="data.csv",csv_sha256=_digest(table),training_started=False,
                 owner_review_required=True,
                 note=("Ordered local-hour labels and observed rental counts only; no model, split, or approval to train."
                       if source=="seoul-bike-hours" else "Listed inputs, one selected answer, and a non-predictor hull-form group are present; no model, split, or approval to train."
                       if source=="yacht-resistance" else "Listed inputs, one selected answer, and a non-predictor base-shape group are present; no model, split, or approval to train."
                       if item.get("group_column") else "Only the listed inputs and one selected answer are present; no model, split, or approval to train."))
    if review_raw is not None:
        receipt["source_review_sha256"]=_digest(review_raw)
    # A coordinator may supply a short revision guard around local publication.
    # No data transfer or conversion occurs while that guard is held.
    with publish_guard(), new_run(output) as tmp:
        (tmp/"data.csv").write_bytes(table)
        if review_raw is not None:
            (tmp/"source-review.json").write_bytes(review_raw)
        (tmp/"source-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return receipt

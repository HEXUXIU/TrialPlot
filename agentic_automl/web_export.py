"""Portable local-model download: fixed verified files, no raw training data."""
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timedelta
import hashlib
import io
import os
from pathlib import Path
import stat
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from .desk_prepare import _ready
from .idea_revision import _open
from .public_data import _digest
from .web_plan import _read, marker_path
from .web_run import _inspect, _json, FILES

MAX_MODEL_BYTES=128*1024*1024


def _csv(rows):
    b=io.StringIO(newline="")
    csv.writer(b,lineterminator="\n").writerows(rows)
    return b.getvalue().encode("utf-8")


def _clock(minute,basis):
    day,offset=divmod(minute,1440)
    stamp=datetime.fromordinal(day)+timedelta(minutes=offset)
    return stamp.isoformat(timespec="minutes")+("Z" if basis=="utc" else "")


def _guide(kind,manifest,model_name,sha,candidate):
    files={}
    if kind=="table-classification":
        fields=manifest["input_columns"]
        command="agentic-automl predict --model model.joblib --csv input-template.csv --trust-local-model"
        before="先用 agentic-automl check-bundle --bundle . 核对文件及环境。"
        setup="填写 input-template.csv 的表头下方，每行是一次待预测的新记录；保留列名和顺序，不添加答案列。"
        env=manifest["environment"]
        files["input-template.csv"]=_csv([fields])
    elif kind=="text-classification":
        command="agentic-automl predict-text --bundle . --csv input-template.csv --trust-local-model"
        before="预测器会核对模型指纹与依赖版本。词表和答案名称可能透露训练内容，分享前请核对。"
        setup="在 input-template.csv 的表头下方，每行填写一段新的文字。无需答案、来源或原始训练表。"
        files["input-template.csv"]=_csv([[manifest["config"]["text_column"]]])
        env=manifest["dependencies"]
    elif kind=="numeric-prediction":
        fields=manifest["feature_columns"]
        command="agentic-automl predict-numeric --bundle . --csv input-template.csv --trust-local-model"
        before="预测器会核对模型指纹与训练时的依赖版本。"
        setup="填写 input-template.csv 的表头下方，每行是一次待预测的新记录；保留列名和顺序，不添加答案列。"
        env=manifest["dependencies"]
        files["input-template.csv"]=_csv([fields])
    else:
        c=manifest["config"];step=c["step_minutes"];at=c["last_audited_minute"]+step
        label=_clock(at,c["time_basis"])
        command=f"agentic-automl predict-forecast --bundle . --at {label}"
        before="预测器会核对模型指纹与训练时的依赖版本。"
        setup="命令示例是原资料之后的第一个时间点。每次只预测一个之后的新时间点，使用同一时间刻度。"
        if c["lag_steps"]:
            command+=" --history history-template.csv"
            setup+=" 示例 history-template.csv 已列出该时点需要的早期时间。请填入真正已知的观测值；换预测时间就相应换历史时间。不能把未来值或猜测当成已观测值。"
            files["history-template.csv"]=_csv([[c["time_column"],c["target_column"]],
                *[[_clock(at-lag*step,c["time_basis"]),""] for lag in sorted(c["lag_steps"],reverse=True)]])
        command+=" --trust-local-model"
        env=manifest["dependencies"]
    source=(f'所用公开资料（经试田选择字段、按已审查方案划分或提取）：\n- {candidate["citation"]}\n- {candidate["doi"]} · {candidate["license"]}\n- 来源限制：{candidate["limitations"]}'
            if candidate is not None else "资料来源：你自己选择的本地表格。没有自动公开来源，也未核验你分享资料或模型的权利。")
    versions="\n".join(f"- {k}: {v}" for k,v in sorted(env.items()))
    files["README.md"]=(f"""# 试田 · 我的模型

这是你本机生成的模型文件及原始清单；没有打包原始训练表、分组记录、研究想法或试验报告。
模型本身可能保留训练派生的信息，清单也包含任务字段。分享前请先核对这些内容。
Joblib 可以执行代码，只加载你自己生成且信任的模型；文件指纹只用于核对内容，不证明安全。

## 在自己的电脑上使用

解压到新目录，打开这个目录。使用与训练时相同版本的 TrialPlot 和相匹配的 Python 环境。
{setup}
{before}

在该目录运行：

```sh
{command}
```

模板只有列名或待填写的历史时间，没有训练样本，也没有自动生成答案。
试验分数不保证在新资料上准确。

训练时记录的版本（仅供匹配，不保证跨系统、跨版本兼容）：
{versions}

{source}

模型文件：`{model_name}`
SHA-256：`{sha}`
""").encode("utf-8")
    return files


@contextmanager
def portable_model(desk,bundle,revision,source_revision,sha):
    plan=bundle.parent/"plan.json"
    raw,draft=_read(plan,bundle)
    if (raw is None or _digest(raw)!=sha or draft["desk_revision"]!=revision
            or draft["desk_source_revision"]!=source_revision):
        raise ValueError("this is not the current confirmed proposal")
    mr,record=_json(marker_path(draft),8192)
    if record.get("status")!="complete" or record.get("plan_sha256")!=sha:
        raise ValueError("only the verified completed model can be downloaded")
    proof,_=_inspect(raw,draft)
    if record.get("proof")!=proof:
        raise ValueError("saved output changed")
    folder=Path(draft["native_draft"]["output"])/"model"
    def guard():
        with closing(_open(desk,write=True)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                latest,_=_ready(db,revision,source_revision)
                current,_=_read(plan,bundle)
                current_marker,_=_json(marker_path(draft),8192)
                if (_digest(latest)!=draft["native_draft"]["source_check"]["source_review_sha256"]
                        or current!=raw or current_marker!=mr):
                    raise ValueError("the desk changed while preparing the download")
            finally:db.rollback()
    with _archive(folder,draft["kind"],proof,draft["native_draft"]["source_check"]["candidate"],guard) as packed:
        yield packed


@contextmanager
def _archive(folder,kind,proof,candidate,guard):
    manifest_name,model_name=FILES[kind]
    manifest_raw,manifest=_json(folder/manifest_name)
    if _digest(manifest_raw)!=proof["manifest_sha256"]:
        raise ValueError("manifest changed during export")
    extras=_guide(kind,manifest,model_name,proof["model_sha256"],candidate)
    with tempfile.SpooledTemporaryFile(max_size=4*1024*1024,mode="w+b") as archive:
        # Joblib already has its own encoding; don't spend CPU on recompression.
        # Hash the exact bytes written, not merely the source file read earlier.
        with ZipFile(archive,"w",compression=ZIP_STORED) as z:
            z.writestr(ZipInfo(manifest_name),manifest_raw)
            for name,value in extras.items():
                z.writestr(ZipInfo(name),value)
            h=hashlib.sha256();size=0
            fd=os.open(folder/model_name,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0))
            with os.fdopen(fd,"rb") as f,z.open(ZipInfo(model_name),"w") as w:
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ValueError("model is not a regular local file")
                for block in iter(lambda:f.read(1024*1024),b""):
                    size+=len(block)
                    if size>MAX_MODEL_BYTES:raise ValueError("model exceeds export limit")
                    h.update(block);w.write(block)
            if size!=proof["model_bytes"] or h.hexdigest()!=proof["model_sha256"]:
                raise ValueError("model changed during download preparation")
        length=archive.tell()
        archive.seek(0)
        # The exact accepted run must remain current just before delivery.
        guard()
        yield archive,length


@contextmanager
def portable_private_model(desk,revision,private_revision,plan_revision,sha):
    from .private_checks import _current, _row, _checked_json
    from .private_execute import _execution, _out, _inspect as inspect_private

    def checked(db):
        rev,card,_=_current(db,revision,private_revision)
        saved=_row(db,rev,card)
        if (not saved or saved["plan_revision"]!=plan_revision or saved["plan_sha256"]!=sha):
            raise ValueError("confirm the exact current private proposal")
        row=_execution(db,plan_revision)
        if row is None or row[:2]!=(sha,"complete"):
            raise ValueError("only a verified finished private run may be downloaded")
        return saved,row

    with closing(_open(desk,write=False)) as db:
        db.execute("BEGIN")
        saved,row=checked(db)
    out=_out(desk,revision,private_revision,plan_revision)
    proof,_=inspect_private(out,saved)
    if proof!=_checked_json(row[2],row[3]):raise ValueError("private output changed")

    def guard():
        with closing(_open(desk,write=True)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if checked(db)!=(saved,row):raise ValueError("private selection changed while preparing download")
            finally:db.rollback()
    with _archive(out/"model",saved["plan"]["kind"],proof,None,guard) as packed:
        yield packed

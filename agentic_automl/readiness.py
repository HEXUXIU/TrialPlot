"""Offline onboarding checks: no training, installations, or model execution."""
from contextlib import closing
import importlib
from importlib import metadata, resources
import io
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys

# These stable-release ranges mirror pyproject.toml. SciPy is a transitive
# dependency: no artificial version floor is invented for it.
REQUIRED=(("numpy","numpy",(1,24),(3,0)),("scipy","scipy",None,None),
          ("scikit-learn","sklearn",(1,5),(2,0)),("joblib","joblib",(1,3),(2,0)),
          ("threadpoolctl","threadpoolctl",(3,0),(4,0)))
IMAGE=("Pillow","PIL",(10,0),(14,0))


def _release(value):
    # Bounds concern major/minor releases. Do not silently declare dev/rc
    # versions supported or attempt to parse unfamiliar version strings.
    m=re.fullmatch(r"(\d+)(?:\.(\d+))?(?:\.\d+)*(?:\.post\d+)?(?:\+[A-Za-z0-9._-]+)?",value)
    return (int(m[1]),int(m[2] or 0)) if m else None


def _dependency(spec,version,import_module,zh):
    name,module,minimum,maximum=spec
    try:installed=version(name)
    except metadata.PackageNotFoundError:installed=None
    row={"component":name,"version":installed,"status":"available",
         "supported_range":f">={minimum[0]}.{minimum[1]},<{maximum[0]}.{maximum[1]}" if minimum else None}
    if installed is None:row["status"]="missing"
    else:
        rel=_release(installed)
        if rel is None or (minimum is not None and not minimum<=rel<maximum):
            row["status"]="version_not_supported"
        else:
            try:
                imported=import_module(module)
                if getattr(imported,"__version__",installed)!=installed:
                    row["status"]="version_mismatch"
            except Exception:row["status"]="cannot_import"
    if row["status"]!="available":
        row["next_step"]=("在这个项目的独立 Python 环境中，按安装说明修复此组件（python -m pip install .），再运行 doctor；不会自动安装。" if zh else
                          "In this project’s virtual environment, follow setup to repair this component (python -m pip install .), then run doctor again. No automatic install.")
    return row


def _core_probe():
    import numpy as np
    from scipy.linalg import solve
    from sklearn.feature_extraction.text import HashingVectorizer
    from .core import _read_csv
    x,_,_,_=_read_csv(Path("."),"",training=False,expected_columns=["measure","kind"],categorical_columns=["kind"],
                     snapshot=b"measure,kind\n1.5,blue\n2,red\n")
    if x.tolist()!=[[1.5,"blue"],[2.0,"red"]] or not np.allclose(solve([[2.,0.],[0.,4.]],[4.,8.]),[2.,2.]):
        raise ValueError("native calculation check")
    # Stateless transformation, not fitting a model or vocabulary.
    if HashingVectorizer(n_features=8).transform(["trialplot check"]).shape!=(1,8):
        raise ValueError("stateless transform check")


def _numeric_probe():
    from .numeric_trial import _number
    from .numeric_run import _prediction_rows
    if _number("1.25",2,0,"measurement")!=1.25 or not callable(_prediction_rows):raise ValueError("numeric check")


def _text_probe():
    from .text_run import _prediction_value
    if _prediction_value(" ＡＢＣ  Test ",{"text_policy":"normalized"},2)!="abc test":
        raise ValueError("text check")


def _forecast_probe():
    from .forecast_check import _parse_series
    from .forecast_run import _features
    _,_,positions,answers,_=_parse_series(b"time,value\n2024-01-01T00:00,2\n2024-01-01T01:00,3\n","time","value","local-label")
    t=max(positions)+60
    if _features(t,answers,60,[1,2])[-2:]!=[3.,2.]:raise ValueError("forecast check")


def _image_probe():
    from PIL import Image
    from .image_check import _image_key
    for name,suffix in (("PNG",".png"),("JPEG",".jpg")):
        image=Image.new("RGB",(3,2),(90,20,10))
        buffer=io.BytesIO();image.save(buffer,format=name)
        _,w,h,mode,_,pixels=_image_key(buffer.getvalue(),suffix,10,capture_view="original-rgb")
        if (w,h,mode,len(pixels))!=(3,2,"RGB",18):raise ValueError("image codec check")


def _desk_probe():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE trial (value INTEGER)")
        db.execute("INSERT INTO trial VALUES (3)")
        if db.execute("SELECT value FROM trial").fetchone()!=(3,):raise ValueError("local state check")
    assets=resources.files("agentic_automl").joinpath("web_assets")
    if any(not assets.joinpath(name).read_bytes() for name in ("index.html","desk.js","desk.css")):
        raise ValueError("desk assets missing")


def _provider(backend,model,zh):
    p={"status":"optional_not_configured","execution_tested":False}
    if backend is None and model is None:
        p["next_step"]="本地讨论模型可选；没有它也能使用本地试验。" if zh else "A local discussion model is optional; local trials work without it."
        return p
    p["status"]="files_not_ready"
    try:
        if backend is None or model is None:raise ValueError
        backend,model=Path(backend),Path(model)
        if not backend.is_file() or not os.access(backend,os.X_OK) or not model.is_file():raise ValueError
        fd=os.open(model,os.O_RDONLY|getattr(os,"O_NONBLOCK",0))
        with os.fdopen(fd,"rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode) or f.read(4)!=b"GGUF":raise ValueError
        p["status"]="files_found_not_run"
    except (OSError,ValueError,TypeError):
        pass
    p["next_step"]=(("已找到可执行程序与 GGUF 文件头；尚未运行、验证权重完整性或可用内存。" if p["status"]=="files_found_not_run"
                    else "请选一个可执行的本地讨论程序和 GGUF 模型文件。暂时不需要配置它；不会读取其他路径。") if zh
                    else ("Executable and GGUF header found; execution, complete weights and memory have not been tested." if p["status"]=="files_found_not_run"
                          else "Choose an executable and local GGUF model if desired. No other paths are searched."))
    return p


def report(*,language="en",require_images=False,backend=None,model=None,version=metadata.version,
           import_module=importlib.import_module,python=sys.version_info,probes=None,media_support=None):
    if language not in ("en","zh"):raise ValueError("choose en or zh")
    zh=language=="zh"
    names={"desk":("Local research desk","本机研究桌"),"table":("Table classification","表格分类"),
           "numeric":("Numerical prediction","数值预测"),"text":("Text classification","文字分类"),
           "forecast":("One-step forecast","下一次观测预测"),"image":("Image classification (optional)","图片分类（可选）")}
    calls=probes if probes is not None else {"desk":_desk_probe,"table":_core_probe,"numeric":_numeric_probe,
                                              "text":_text_probe,"forecast":_forecast_probe,"image":_image_probe}
    old=tuple(python[:2])<(3,10)
    deps=[] if old else [_dependency(spec,version,import_module,zh) for spec in REQUIRED]
    pillow=None if old else _dependency(IMAGE,version,import_module,zh)
    base=not old and all(d["status"]=="available" for d in deps)
    def check(key,allowed,blocked):
        status=blocked
        if allowed:
            try:calls[key]();status="checked"
            except Exception:status="native_check_failed"
        return {"id":key,"label":names[key][int(zh)],"status":status,
                "next_step":(("可以开始核对样本（还没有训练）。" if zh else "You can review examples next; no training has run.") if status=="checked" else
                             ("先修复这项功能所需的环境，再重新检查；也可以先记录想法。" if zh else "Review the missing component before using this workflow. You can still keep an idea."))}
    workflows=[check("desk",not old,"python_too_old")]+[check(k,base,"dependencies_needed") for k in ("table","numeric","text","forecast")]
    if pillow is not None and pillow["status"]=="available" and base:
        if media_support is None:
            from .local_media import supports_safe_media_open
            media_support=supports_safe_media_open
        try:media=bool(media_support())
        except Exception:media=False
    else:media=False
    image_ok=base and pillow is not None and pillow["status"]=="available" and media
    image=check("image",image_ok,"dependencies_needed" if not base else "platform_not_supported" if pillow and pillow["status"]=="available" else "optional_dependency_needed")
    if image["status"]=="optional_dependency_needed":
        image["next_step"]=("只有要处理图片时，才在项目环境安装图片支持（pip install '.[images]'）。" if zh else
                            "Only for pictures: install the image extra in the project environment (pip install '.[images]').")
    workflows.append(image)
    try:project_version=version("agentic-automl")
    except metadata.PackageNotFoundError:project_version=None
    ready=base and all(w["status"]=="checked" for w in workflows if w["id"]!="image" or require_images)
    return {"state":"ready_for_local_checks" if ready else "setup_needed","python":".".join(map(str,python[:3])),
            "python_supported":not old,"trialplot_version":project_version,"required_dependencies":deps,
            "python_next_step":(("选择 Python 3.10 或更新版本，再重新检查。" if zh else "Select Python 3.10 or later and check again.") if old else None),
            "optional_image_dependency":pillow,"workflows":workflows,"discussion":_provider(backend,model,zh),
            "require_images":require_images,"network_used":False,"training_started":False,"installed_anything":False,
            "limit":("只运行小型本地计算、格式解析和文件能力检查。没有训练、读取个人样本、连接服务、验证模型权重完整性或估算内存容量。" if zh else
                     "Only tiny local calculations, parsing and capabilities checked. No training, personal samples, network services, full model integrity or memory capacity tested.")}

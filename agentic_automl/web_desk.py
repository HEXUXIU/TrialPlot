"""Local browser research desk. Fixed loopback origin, no remote service."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from contextlib import contextmanager
import io
import hashlib
import binascii
import tempfile
import threading
from importlib.resources import files
import json
from pathlib import Path
import secrets
import sqlite3

from .idea_revision import open_desk,record_revision
from .intent import draft_intent
from .desk_source import ROUTE_KIND,save_desk_source
from .public_data import public_candidates
from .desk_prepare import prepare_desk_public_data
from .public_trial import check_public_bundle
from .web_plan import current_plan,save_plan
from .web_run import submit_run
from .web_export import portable_model,portable_private_model
from .private_csv import MAX_PRIVATE_CSV,store_private_csv,save_private_roles
from .private_checks import save_private_audit,save_private_plan,PrivateAuditError

from .private_execute import submit_private_run,current_execution
from .desk_discussion import get_discussion,submit_discussion,submit_discussion_reply,configured_paths

MAX_BODY=64*1024
MAX_SOURCE_BODY=1024*1024
MAX_PRIVATE_BODY=3*1024*1024
STATIC={"/":("index.html","text/html; charset=utf-8"),
        "/desk.css":("desk.css","text/css; charset=utf-8"),
        "/desk.js":("desk.js","text/javascript; charset=utf-8")}


def _raw(draft):
    return (json.dumps(draft,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def _with_candidates(report):
    route=(report.get("idea") or {}).get("route")
    kind=ROUTE_KIND.get(route)
    report["source_choices"]=[c for c in public_candidates()["candidates"] if c["kind"]==kind] if kind else []
    from .starter_data import choices
    report["starter_choices"]=choices(route)
    return report


def _empty():
    return dict(state="empty_desk",idea=None,revision=None,question=None,
                current_source=None,private_source=None,source_choices=[],starter_choices=[],success_conditions=None,success_comparison=None,prepared_data=None,trial_plan=None,data_preparing=False,training_started=False,training_permission=False)


class Desk:
    def __init__(self,path,discussion=None):
        self.discussion=discussion
        self.path=Path(path).absolute()
        self.work=self.path.parent/(self.path.name+".trialplot")
        self.prepare_lock=threading.Lock()
        self.readiness_lock=threading.Lock()
        self.starter_revision=None
        self.collection_revision=None
        self.starter_lock=threading.Lock()
        self.measurement_revision=None
        self.measurement_preview=None
        self.measurement_plan=None
        self.measurement_check=None
        self.measurement_finished=None
        self.measurement_runs=set()
        self.measurement_lock=threading.Lock()
        self.image_review_ticket=None
        self.image_plan_ticket=None
        self.image_finished=None
        self.image_lock=threading.Lock()
        self.image_review_revision=None  # Session-only consent; never stores pictures or the report.

    def bundle_path(self,revision,source_revision):
        return self.work/revision/source_revision/"data"

    def decorate(self,report):
        report=_with_candidates(report)
        report["prepared_data"]=None
        report["trial_plan"]=None
        report["success_conditions"]=None
        report["success_comparison"]=None
        report["data_preparing"]=self.prepare_lock.locked()
        report["discussion"]={"configured":self.discussion is not None,"state":"not_requested"}
        if report.get("revision") and report.get("idea"):
            try:report["discussion"]=get_discussion(self.path,report["revision"],self.discussion is not None)
            except (ValueError,OSError,TypeError,sqlite3.Error):report["discussion"]={"configured":self.discussion is not None,"state":"unavailable"}
        active=report.get("current_source")
        if active and active["review"]["state"]=="source_review_ready":
            bundle=self.bundle_path(report["revision"],active["source_revision"])
            if bundle.exists() or bundle.is_symlink():
                try:
                    if bundle.is_symlink():
                        raise ValueError("not a local prepared folder")
                    check=check_public_bundle(bundle)
                    if check.get("source_review_sha256")!=active["review_sha256"]:
                        raise ValueError("source review differs")
                    report["prepared_data"]=dict(state="prepared_and_verified",rows=check["candidate"]["rows"],
                        csv_sha256=check["csv_sha256"],source=check["candidate"]["source"],
                        answer_column=check["candidate"]["answer_column"])
                except (ValueError,OSError):
                    report["prepared_data"]={"state":"prepared_needs_review"}
                if report["prepared_data"]["state"]=="prepared_and_verified":
                    try:
                        report["trial_plan"]=current_plan(self.path,bundle)
                    except (ValueError,OSError,TypeError,KeyError):
                        report["trial_plan"]={"state":"plan_needs_review"}
                    plan_state=(report["trial_plan"] or {}).get("state")
                    if plan_state=="run_complete":
                        report["training_started"]=True
                    elif plan_state in ("run_submitted","run_not_verified","plan_needs_review"):
                        report["training_started"]=None  # do not claim fit/no fit without verified evidence
        private=report.get("private_source")
        trial=private.get("trial") if private else None
        if trial and trial.get("plan_revision"):
            try:
                trial["execution"]=current_execution(self.path,report["revision"],private["private_revision"],
                                  trial["plan_revision"],trial["plan_sha256"])
            except (ValueError,OSError,TypeError,KeyError):
                trial["execution"]={"state":"run_not_verified"}
            status=(trial["execution"] or {}).get("state")
            if status:report["training_started"]=True if status=="run_complete" else None
        from .desk_success import read_conditions,compare_conditions
        try:
            report["success_conditions"]=read_conditions(self.path,report["revision"],report["idea"])
        except (ValueError,TypeError,KeyError,OSError,sqlite3.Error):
            report["success_conditions"]={"state":"needs_review"}
        # Compare only after native verification has exposed a completed run.
        execution=(trial or {}).get("execution") if private else report["trial_plan"]
        if execution and execution.get("state")=="run_complete":
            kind=private["kind"] if private else execution["kind"]
            report["success_comparison"]=compare_conditions(report["success_conditions"],execution["result"],kind)
        return report

    def prepare(self,current,data):
        active=current.get("current_source")
        if (not active or data.get("source_revision")!=active["source_revision"]
                or active["review"]["state"]!="source_review_ready"):
            raise ValueError("先核对当前资料。")
        if current.get("prepared_data") is not None:
            raise ValueError("这份资料已经存在，不能覆盖。")
        revision,token=current["revision"],active["source_revision"]
        output=self.bundle_path(revision,token)
        if not self.prepare_lock.acquire(blocking=False):
            raise ValueError("这张桌子正在准备资料，请稍后重新查看，不会重复准备。")
        try:
            opts=dict(confirmed_revision=revision,confirmed_source_revision=token)
            if data.get("mode")=="download" and set(data)=={"revision","source_revision","mode"}:
                prepare_desk_public_data(self.path,output,allow_public_data=True,**opts)
            elif data.get("mode")=="file" and set(data)=={"revision","source_revision","mode","content_base64"}:
                encoded=data["content_base64"]
                size=active["review"]["source_candidate"]["source_bytes"]
                if not isinstance(encoded,str) or len(encoded)!=4*((size+2)//3):
                    raise ValueError("选择的文件不是这份已核对的原始资料。")
                try:
                    raw=base64.b64decode(encoded,validate=True)
                except (binascii.Error,ValueError):
                    raise ValueError("原档没有完整到达。") from None
                if len(raw)!=size:
                    raise ValueError("选择的文件与这份原档大小不一致。")
                with tempfile.TemporaryDirectory(prefix="trialplot-web-source-") as td:
                    source=Path(td)/"source"
                    source.write_bytes(raw)
                    prepare_desk_public_data(self.path,output,source_file=source,**opts)
            else:
                raise ValueError("请选择下载公开原档，或使用这一份本地原档。")
        finally:
            self.prepare_lock.release()
        return self.read()

    def plan(self,current,data):
        active=current.get("current_source")
        prepared=current.get("prepared_data")
        if (not active or not prepared or prepared["state"]!="prepared_and_verified"
                or data.get("source_revision")!=active["source_revision"]):
            raise ValueError("先核对并准备当前资料。")
        old=current.get("trial_plan")
        if old and old["state"]!="plan_ready_not_started":
            raise ValueError("原方案需要重新核对，不会自动覆盖。")
        if data.get("previous_plan")!=(old["sha256"] if old else None):
            raise ValueError("方案已经更新。")
        common={"revision","source_revision","previous_plan"}
        kind=active["review"]["source_candidate"]["kind"]
        if kind=="rolling-forecast":
            keys={"validation_start","review_start","lag_steps","use_all_eligible_history"}
        else:
            keys={"budget"}
        if set(data)!=common|keys:
            raise ValueError("请明确每一项试验选择。")
        choices={k:data[k] for k in keys}
        save_plan(self.path,self.bundle_path(current["revision"],active["source_revision"]),
                  current["revision"],active["source_revision"],data["previous_plan"],choices)
        return self.read()

    def run(self,current,data):
        active=current.get("current_source")
        plan=current.get("trial_plan")
        if (set(data)!={"revision","source_revision","plan_sha256"}
                or not active or not plan or plan["state"]!="plan_ready_not_started"
                or data["source_revision"]!=active["source_revision"] or data["plan_sha256"]!=plan["sha256"]):
            raise ValueError("重新核对当前方案。")
        submit_run(self.path,self.bundle_path(current["revision"],active["source_revision"]),
                   current["revision"],active["source_revision"],data["plan_sha256"])
        return self.read()

    @contextmanager
    def image_download(self,data):
        if not self.image_lock.acquire(blocking=False):
            raise ValueError("image review busy")
        try:
            current=self.read();finished=self.image_finished
            if (not finished or current["revision"]!=data["revision"]
                    or finished[:3]!=(data["revision"],data["image_plan_sha256"],data["bundle_sha256"])
                    or hashlib.sha256(finished[3]).hexdigest()!=data["bundle_sha256"]):
                raise ValueError("only the current verified image bundle can be downloaded")
            with io.BytesIO(finished[3]) as archive:
                yield archive,len(finished[3])
        finally:self.image_lock.release()

    @contextmanager
    def measurement_download(self,data):
        if not self.measurement_lock.acquire(blocking=False):raise ValueError("measurement operation busy")
        try:
            current=self.read();finished=self.measurement_finished
            if (not finished or current["revision"]!=data["revision"]
                    or finished[:3]!=(data["revision"],data["measurement_check_sha256"],data["bundle_sha256"])
                    or hashlib.sha256(finished[3]).hexdigest()!=data["bundle_sha256"]):
                raise ValueError("only the current verified measurement model can be downloaded")
            with io.BytesIO(finished[3]) as archive:yield archive,len(finished[3])
        finally:self.measurement_lock.release()

    def export(self,data):
        if isinstance(data,dict) and set(data)=={"revision","measurement_check_sha256","bundle_sha256"}:
            return self.measurement_download(data)
        if isinstance(data,dict) and set(data)=={"revision","image_plan_sha256","bundle_sha256"}:
            return self.image_download(data)
        current=self.read()
        if isinstance(data,dict) and set(data)=={"revision","private_revision","plan_revision","plan_sha256"}:
            private=current.get("private_source");trial=private.get("trial") if private else None
            if (not trial or (trial.get("execution") or {}).get("state")!="run_complete"
                    or data["revision"]!=current["revision"] or data["private_revision"]!=private["private_revision"]
                    or data["plan_revision"]!=trial["plan_revision"] or data["plan_sha256"]!=trial["plan_sha256"]):
                raise ValueError("review the exact finished private trial")
            return portable_private_model(self.path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"])
        active=current.get("current_source")
        plan=current.get("trial_plan")
        if (not isinstance(data,dict) or set(data)!={"revision","source_revision","plan_sha256"}
                or not active or not plan or plan["state"]!="run_complete"
                or data["revision"]!=current["revision"] or data["source_revision"]!=active["source_revision"]
                or data["plan_sha256"]!=plan["sha256"]):
            raise ValueError("请重新核对当前已完成的试验。")
        return portable_model(self.path,self.bundle_path(current["revision"],active["source_revision"]),
                              current["revision"],active["source_revision"],data["plan_sha256"])

    def read(self):
        if not self.path.exists() and not self.path.is_symlink():
            return dict(_empty(),discussion={"configured":self.discussion is not None,"state":"not_requested"})
        return self.decorate(open_desk(self.path,language="zh"))

    def act(self,action,data):
        if not isinstance(data,dict):
            raise ValueError("需要一份明确的选择。")
        current=self.read()
        revision=data.get("revision")
        if current["revision"]!=revision:
            raise ValueError("想法已经更新，先看看现在的版本。")
        idea=current["idea"]
        if action=="idea" and set(data)=={"revision","goal"}:
            draft=draft_intent(data["goal"],language="zh")
            record_revision(self.path,_raw(draft),create=idea is None,
                            expected_revision=revision,save_draft=True)
            self.image_review_revision=None;self.image_review_ticket=None;self.image_plan_ticket=None;self.image_finished=None;self.starter_revision=None;self.collection_revision=None;self.measurement_revision=None;self.measurement_preview=None;self.measurement_plan=None;self.measurement_check=None;self.measurement_finished=None;self.measurement_runs=set()
            return self.read()
        if idea is None:
            raise ValueError("先把你的想法留在研究桌上。")
        if action in ("measurement-header","measurement-plan","measurement-export","measurement-check","measurement-run"):
            if not self.measurement_lock.acquire(blocking=False):
                raise ValueError("another measurement operation is running")
            try:
                if (self.measurement_revision!=revision or current["state"]!="idea_review_needed"
                        or idea["route"] not in ("numeric-measurements","numeric-measurement-resume")):
                    raise ValueError("confirm the current numerical measurement idea")
                from .web_measurement import header,inspect,check
                base={"revision","content_base64"}
                goal_sha=idea["goal_sha256"]
                if action=="measurement-header" and set(data)==base:
                    report=header(data["content_base64"])
                elif action in ("measurement-plan","measurement-export"):
                    keys=base|{"candidate_sha256","choices"}
                    if action=="measurement-export":keys.add("plan_sha256")
                    if (set(data)!=keys or idea["route"]!="numeric-measurements"
                            or self.measurement_preview!=(revision,data["candidate_sha256"])):
                        raise ValueError("review the exact candidate header")
                    if action=="measurement-export" and self.measurement_plan!=(revision,data["candidate_sha256"],data["plan_sha256"]):
                        raise ValueError("review the exact proposed measurement plan")
                    report=inspect(data["content_base64"],data["candidate_sha256"],data["choices"],goal_sha,
                                   export_sha=data.get("plan_sha256"))
                elif action in ("measurement-check","measurement-run"):
                    keys=base|{"archive_base64","sheet_base64","actual_measurements"}
                    running=action=="measurement-run"
                    if running:keys|={"check_token","check_sha256","plan_sha256","answered_csv_sha256","confirmed_training"}
                    if set(data)!=keys or data["actual_measurements"] is not True:
                        raise ValueError("confirm actual measurements")
                    if running:
                        accepted=self.measurement_check
                        if (data["confirmed_training"] is not True or accepted!=(revision,data["check_token"],data["check_sha256"],
                                data["plan_sha256"],data["answered_csv_sha256"],True) or data["check_sha256"] in self.measurement_runs):
                            raise ValueError("confirm one current complete measurement check")
                        training={k:data[k] for k in ("check_sha256","plan_sha256","answered_csv_sha256")}
                        report,packed=check(data["content_base64"],data["archive_base64"],data["sheet_base64"],goal_sha,training=training)
                    else:report=check(data["content_base64"],data["archive_base64"],data["sheet_base64"],goal_sha)
                else:raise ValueError("choose the exact measurement operation")
                after=self.read()
                if after["revision"]!=revision or self.measurement_revision!=revision:
                    raise ValueError("idea changed during measurement review")
                if action=="measurement-header":
                    if self.measurement_preview!=(revision,report["candidate_sha256"]):
                        self.measurement_check=None;self.measurement_finished=None
                    self.measurement_preview=(revision,report["candidate_sha256"]);self.measurement_plan=None
                elif action=="measurement-plan":
                    if self.measurement_plan!=(revision,report["candidate_sha256"],report["plan_sha256"]):
                        self.measurement_check=None;self.measurement_finished=None
                    self.measurement_plan=(revision,report["candidate_sha256"],report["plan_sha256"])
                elif action=="measurement-check":
                    check_token=secrets.token_hex(32)
                    self.measurement_check=(revision,check_token,report["check_sha256"],report["plan_sha256"],
                                            report["answered_csv_sha256"],report["total_missing_answers"]==0)
                    if self.measurement_finished and self.measurement_finished[:2]!=(revision,report["check_sha256"]):
                        self.measurement_finished=None
                    report["check_token"]=check_token
                    report["already_trained"]=report["check_sha256"] in self.measurement_runs
                    if self.measurement_finished:report["completed_run"]=self.measurement_finished[4]
                elif action=="measurement-run":
                    if self.measurement_check!=accepted:raise ValueError("measurement check changed during fitting")
                    self.measurement_runs.add(report["check_sha256"])
                    self.measurement_finished=(revision,report["check_sha256"],report["bundle_sha256"],packed,report)
                return {"revision":revision,action.replace("-","_"):report}
            finally:self.measurement_lock.release()
        if action=="success-conditions":
            if (set(data)!={"revision","previous_token","note","target"} or current["state"]!="idea_review_needed"
                    or current.get("current_source") or current.get("private_source")):
                raise ValueError("agree on conditions before choosing a source")
            from .desk_success import save_conditions
            save_conditions(self.path,revision,data["previous_token"],data["note"],data["target"])
            return self.read()
        if action=="collection-template":
            from .desk_collection import collection_template
            if (set(data)!={"revision","fields","confirmed"} or self.collection_revision!=revision
                    or current["state"]!="idea_review_needed" or current.get("private_source") or current.get("current_source")):
                raise ValueError("confirm the current sample-free idea")
            report=collection_template(idea["route"],data["fields"],data["confirmed"])
            after=self.read()
            if (after["revision"]!=revision or self.collection_revision!=revision
                    or after.get("private_source") or after.get("current_source")):
                raise ValueError("the idea or source changed")
            return {"revision":revision,"collection_template":report}
        if action=="starter-prepare":
            if not self.starter_lock.acquire(blocking=False):raise ValueError("starter preparation busy")
            try:
                from .starter_data import CATALOG,prepare_text,prepare_images
                key=data.get("starter")
                if (key not in CATALOG or self.starter_revision!=revision or CATALOG[key]["route"]!=idea["route"]
                        or data.get("practice_only") is not True or current["state"]!="idea_review_needed"):
                    raise ValueError("choose the confirmed practice source first")
                required={"revision","starter","practice_only"}
                if key=="sentiment-practice":
                    if set(data)!=required|{"content_base64"}:raise ValueError("choose the reviewed archive")
                    report=prepare_text(data["content_base64"])
                else:
                    if set(data)!=required:raise ValueError("choose bundled digits explicitly")
                    report=prepare_images()
                if self.read()["revision"]!=revision or self.starter_revision!=revision:
                    raise ValueError("idea changed during preparation")
                return {"revision":revision,"starter_prepared":report}
            finally:self.starter_lock.release()
        if action in ("private-forecast-preview","private-forecast-predict"):
            private=current.get("private_source");trial=private.get("trial") if private else None
            execution=trial.get("execution") if trial else None
            if (not private or private["kind"]!="rolling-forecast"
                    or not execution or execution["state"]!="run_complete"
                    or data.get("model_sha256")!=execution["result"]["model_sha256"]):
                raise ValueError("review current completed forecast model")
            from .web_forecast import evaluate
            run=action=="private-forecast-predict"
            return {"revision":revision,("forecast_prediction" if run else "forecast_preview"):evaluate(self.path,data,run=run)}
        if action=="private-table-predict":
            private=current.get("private_source");trial=private.get("trial") if private else None
            execution=trial.get("execution") if trial else None
            if (not private or private["kind"] not in ("table-classification","numeric-prediction")
                    or not execution or execution["state"]!="run_complete"
                    or data.get("model_sha256")!=execution["result"]["model_sha256"]):
                raise ValueError("review current completed measurement model")
            from .web_table import predict
            return {"revision":revision,"table_prediction":predict(self.path,data,private["kind"])}
        if action=="private-text-predict":
            private=current.get("private_source");trial=private.get("trial") if private else None
            execution=trial.get("execution") if trial else None
            if (not private or private["kind"]!="text-classification" or not execution
                    or execution["state"]!="run_complete"
                    or data.get("model_sha256")!=execution["result"]["model_sha256"]):
                raise ValueError("review current completed text model")
            from .web_text import predict
            return {"revision":revision,"text_prediction":predict(self.path,data)}
        if action=="private-image-predict":
            if set(data)!={"revision","image_plan_sha256","bundle_sha256","images"} or not self.image_lock.acquire(blocking=False):
                raise ValueError("review the completed local image model first")
            try:
                finished=self.image_finished
                if (not finished or finished[:3]!=(revision,data["image_plan_sha256"],data["bundle_sha256"])
                        or current["state"]!="idea_review_needed" or idea["route"]!="image-classification"
                        or self.read()["revision"]!=revision):
                    raise ValueError("the current image model is not available")
                from .web_image import predict
                report=predict(finished[3],finished[2],finished[4],data["images"])
                if self.read()["revision"]!=revision or self.image_finished is not finished:
                    raise ValueError("model changed during prediction")
                return {"revision":revision,"image_prediction":report}
            finally:self.image_lock.release()
        if action in ("private-image-check","private-image-plan","private-image-run"):
            if not self.image_lock.acquire(blocking=False):
                raise ValueError("image review busy")
            try:
                latest=self.read()
                if latest["revision"]!=revision or latest["state"]!=current["state"]:
                    raise ValueError("image idea changed before review")
                is_plan=action=="private-image-plan";is_run=action=="private-image-run"
                keys={"groups","revision"}
                if is_plan or is_run:keys.add("plan")
                if is_run:keys.update(("plan_sha256","training_per_category"))
                if (set(data) not in (keys,keys|{"class_names"}) or self.image_review_revision!=revision or current["state"]!="idea_review_needed"
                        or idea["route"]!="image-classification"):
                    raise ValueError("confirm an image classification idea first")
                from .web_image import audit
                if "class_names" in data and data["class_names"] is None:raise ValueError("choose category names or omit them")
                names=data.get("class_names")
                plan=data.get("plan")
                ticket=self.image_review_ticket
                if (is_plan or is_run) and (not isinstance(plan,dict) or ticket!=(revision,plan.get("audit_sha256"))):
                    raise ValueError("review the current image snapshot first")
                if is_run:
                    if self.image_plan_ticket!=(revision,data["plan_sha256"]) or self.image_finished is not None:
                        raise ValueError("confirm the current unexecuted image plan")
                    training={k:data[k] for k in ("plan_sha256","training_per_category")}
                    report,packed,pixels=audit(data["groups"],plan,training,names=names)
                else:
                    report=audit(data["groups"],plan,names=names) if is_plan else audit(data["groups"],names=names)
                after=self.read()
                if (after["revision"],after["state"])!=(revision,current["state"]) or self.image_review_revision!=revision:
                    raise ValueError("idea changed during review")
                if is_run:
                    # Publish one immutable, verified archive only after the native fit has completed.
                    if self.image_plan_ticket!=(revision,data["plan_sha256"]) or self.image_review_ticket!=ticket:
                        raise ValueError("image plan changed during training")
                    self.image_finished=(revision,data["plan_sha256"],report["bundle_sha256"],packed,pixels)
                    return {"revision":revision,"image_run":report}
                self.image_finished=None
                if is_plan:
                    self.image_plan_ticket=(revision,report["plan_sha256"])
                    return {"revision":revision,"image_plan":report}
                self.image_review_ticket=(revision,report["audit_sha256"]);self.image_plan_ticket=None
                return {"revision":revision,"image_audit":report}
            finally:self.image_lock.release()
        if action=="confirm" and set(data)=={"revision"}:
            if current["state"]!="idea_review_needed":
                raise ValueError("先完成当前想法的讨论。")
            reviewed=self.decorate(open_desk(self.path,revision,language="zh"))
            if reviewed["state"]=="sample_review_needed":
                if idea["route"] in ("numeric-measurements","numeric-measurement-resume"):
                    if self.measurement_revision!=revision:
                        self.measurement_finished=None;self.measurement_runs=set()
                    self.measurement_revision=revision;self.measurement_preview=None;self.measurement_plan=None;self.measurement_check=None
                from .private_csv import KINDS
                if idea["route"] in KINDS:self.collection_revision=revision
            if reviewed["state"]=="sample_review_needed" and idea["route"] in ("text-classification","image-classification"):
                self.starter_revision=revision
            if reviewed["state"]=="sample_review_needed" and idea["route"]=="image-classification":
                self.image_review_revision=revision
                self.image_review_ticket=None;self.image_plan_ticket=None;self.image_finished=None
            return reviewed
        if action=="discuss" and set(data)=={"revision"}:
            if self.discussion is None or current["state"] not in ("discussion_open","idea_review_needed","research_open"):
                raise ValueError("local advisory discussion is not available in this state")
            submit_discussion(self.path,revision,*self.discussion)
            return self.read()
        if action=="discuss-reply" and set(data)=={"revision","expected_turn","text"}:
            if self.discussion is None or current["state"] not in ("discussion_open","idea_review_needed","research_open"):
                raise ValueError("local advisory discussion is not available in this state")
            submit_discussion_reply(self.path,revision,data["expected_turn"],data["text"],*self.discussion)
            return self.read()
        if action=="source-prepare":
            return self.prepare(current,data)
        if action=="trial-plan":
            return self.plan(current,data)
        if action=="trial-run":
            return self.run(current,data)
        if action=="private-import":
            if set(data)!={"revision","source_revision","private_revision","content_base64"}:
                raise ValueError("choose the current file explicitly")
            encoded=data["content_base64"]
            if not isinstance(encoded,str) or not 1<=len(encoded)<=4*((MAX_PRIVATE_CSV+2)//3):
                raise ValueError("choose a CSV up to 2 MiB")
            try:raw=base64.b64decode(encoded,validate=True)
            except (binascii.Error,ValueError):raise ValueError("invalid local CSV bytes") from None
            store_private_csv(self.path,expected_revision=revision,expected_source_revision=data["source_revision"],
                              expected_private_revision=data["private_revision"],raw=raw)
            return self.read()
        if action=="private-audit":
            if set(data)!={"revision","private_revision","previous_audit","previous_plan","choices"}:raise ValueError("review the current check")
            save_private_audit(self.path,revision=revision,private_revision=data["private_revision"],
                               previous_audit=data["previous_audit"],previous_plan=data["previous_plan"],choices=data["choices"])
            return self.read()
        if action=="private-run":
            if set(data)!={"revision","private_revision","audit_revision","plan_revision","plan_sha256"}:
                raise ValueError("review the exact current proposal")
            submit_private_run(self.path,revision,data["private_revision"],data["audit_revision"],
                               data["plan_revision"],data["plan_sha256"])
            return self.read()
        if action=="private-plan":
            if set(data)!={"revision","private_revision","audit_revision","previous_plan","choices"}:raise ValueError("review the current proposal")
            save_private_plan(self.path,revision=revision,private_revision=data["private_revision"],
                              audit_revision=data["audit_revision"],previous_plan=data["previous_plan"],choices=data["choices"])
            return self.read()
        if action=="private-roles":
            if set(data)!={"revision","private_revision","roles","inputs_confirmed","groups_confirmed"}:
                raise ValueError("review each column and evaluation choice")
            save_private_roles(self.path,expected_revision=revision,expected_private_revision=data["private_revision"],
                               roles=data["roles"],inputs_confirmed=data["inputs_confirmed"],groups_confirmed=data["groups_confirmed"])
            return self.read()
        active=current.get("current_source")
        active_token=active["source_revision"] if active else None
        if action=="source-select" and set(data) in ({"revision","source_revision","source","target"},{"revision","source_revision","private_revision","source","target"}):
            if data["source_revision"]!=active_token:
                raise ValueError("资料讨论已经更新，请重新核对。")
            save_desk_source(self.path,expected_revision=revision,expected_source_revision=active_token,
                             source=data["source"],target=data["target"],expected_private_revision=data.get("private_revision"),language="zh")
            return self.read()
        if action in ("source-answer","source-reset") and active:
            if data.get("source_revision")!=active_token:
                raise ValueError("资料讨论已经更新，请重新核对。")
            review=active["review"]
            c=review["source_candidate"]
            if action=="source-answer" and set(data)=={"revision","source_revision","field","value"}:
                q=review["question"]
                if not q or q["field"]!=data["field"] or not any(x["value"]==data["value"] for x in q["choices"]):
                    raise ValueError("这不是当前的资料问题。")
                edits={q["field"]:data["value"]}
            elif action=="source-reset" and set(data)=={"revision","source_revision"}:
                edits=dict(inputs="unknown",answer="unknown",evaluation="unknown")
            else:
                raise ValueError("这次资料选择与当前的研究桌不符。")
            save_desk_source(self.path,expected_revision=revision,expected_source_revision=active_token,
                             source=c["source"],target=c["answer_column"],language="zh",**edits)
            return self.read()
        choices=dict(idea["proposed"])
        pause=idea["state"]=="intent_paused"
        if action=="answer" and set(data)=={"revision","field","value"}:
            q=current["question"]
            if not q or q["field"]!=data["field"] or not any(c["value"]==data["value"] for c in q["choices"]):
                raise ValueError("这不是当前的问题，请先核对研究桌。")
            choices[q["field"]]=data["value"]
            if choices["answer_kind"]!="forecast":
                choices.update(forecast_horizon="unknown",past_observations="unknown")
        elif action=="pause" and set(data)=={"revision"} and not pause:
            pause=True
        elif action=="resume" and set(data)=={"revision"} and pause:
            pause=False
        else:
            raise ValueError("这个选择与当前研究桌不符。")
        draft=draft_intent(idea["goal"],language="zh",pause=pause,**choices)
        record_revision(self.path,_raw(draft),expected_revision=revision,save_draft=True)
        self.image_review_revision=None;self.image_review_ticket=None;self.image_plan_ticket=None;self.image_finished=None;self.starter_revision=None;self.collection_revision=None;self.measurement_revision=None;self.measurement_preview=None;self.measurement_plan=None;self.measurement_check=None;self.measurement_finished=None;self.measurement_runs=set()
        return self.read()


class DeskServer(ThreadingHTTPServer):
    daemon_threads=True

    def __init__(self,path,port=0,discussion=None):
        self.desk=Desk(path,discussion)
        self.token=secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1",port),Handler)
        self.origin=f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    server_version="TrialPlot"
    protocol_version="HTTP/1.0"

    def log_message(self,*args):
        # No paths, goals, answers or tokens in request logs.
        return

    def reply_headers(self,status,length,content_type,attachment=False):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(length))
        if attachment:self.send_header("Content-Disposition",'attachment; filename="trialplot-model.zip"')
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()

    def reply(self,status,body,content_type):
        self.reply_headers(status,len(body),content_type)
        self.wfile.write(body)

    def download(self,data):
        with self.server.desk.export(data) as (archive,length):
            self.reply_headers(200,length,"application/zip",attachment=True)
            try:
                for block in iter(lambda:archive.read(1024*1024),b""):
                    self.wfile.write(block)
            except OSError:
                # The completed local model remains unchanged; a disconnected
                # client can explicitly request it again.
                return

    def json(self,status,value):
        self.reply(status,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8")

    def local(self):
        return self.headers.get("Host")==self.server.origin.removeprefix("http://")

    def api(self,write=False):
        return (self.local() and secrets.compare_digest(self.headers.get("X-Desk-Token",""),self.server.token)
                and (not write or self.headers.get("Origin")==self.server.origin))

    def do_GET(self):
        if not self.local():
            self.json(403,{"error":"仅限本机研究桌。"});return
        if self.path in STATIC:
            name,mime=STATIC[self.path]
            raw=files("agentic_automl").joinpath("web_assets",name).read_bytes()
            if name=="index.html":
                raw=raw.replace(b"__DESK_TOKEN__",self.server.token.encode())
            self.reply(200,raw,mime);return
        if self.path=="/api/readiness" and self.api():
            desk=self.server.desk
            if not desk.readiness_lock.acquire(blocking=False):
                self.json(409,{"error":"正在检查本机环境，稍后再试即可。"});return
            try:
                from .readiness import report
                provider=desk.discussion
                result=report(language="zh",backend=provider[0] if provider else None,model=provider[1] if provider else None)
                self.json(200,result)
            except (ValueError,TypeError,OSError):
                self.json(409,{"error":"环境检查没有完成。不会训练或安装任何东西。"})
            finally:desk.readiness_lock.release()
            return
        if self.path=="/api/desk" and self.api():
            try:
                self.json(200,self.server.desk.read())
            except (ValueError,OSError,sqlite3.Error):
                self.json(409,{"error":"无法读取这张研究桌。请检查本地文件，原文件不会被覆盖。"})
            return
        self.json(404,{"error":"这里没有这个页面。"})

    def do_POST(self):
        if not self.api(write=True):
            self.json(403,{"error":"请从本机研究桌重新打开页面。"});return
        if self.path not in ("/api/idea","/api/answer","/api/pause","/api/resume","/api/confirm",
                             "/api/source-select","/api/source-answer","/api/source-reset","/api/source-prepare","/api/trial-plan","/api/trial-run","/api/model-download","/api/private-import","/api/private-roles","/api/private-audit","/api/private-plan","/api/private-run","/api/private-image-check","/api/private-image-plan","/api/private-image-run","/api/private-image-predict","/api/private-text-predict","/api/private-table-predict","/api/private-forecast-preview","/api/private-forecast-predict","/api/starter-prepare","/api/collection-template","/api/success-conditions","/api/measurement-header","/api/measurement-plan","/api/measurement-export","/api/measurement-check","/api/measurement-run","/api/discuss","/api/discuss-reply"):
            self.json(404,{"error":"这里没有这个操作。"});return
        try:
            length=int(self.headers.get("Content-Length","-1"))
            limit=MAX_PRIVATE_BODY if self.path in ("/api/private-import","/api/starter-prepare") else MAX_SOURCE_BODY if self.path=="/api/source-prepare" else MAX_BODY
            if self.path in ("/api/measurement-header","/api/measurement-plan","/api/measurement-export","/api/measurement-check","/api/measurement-run"):
                from .web_measurement import BODY_LIMIT
                limit=BODY_LIMIT
            if self.path in ("/api/private-image-check","/api/private-image-plan","/api/private-image-run","/api/private-image-predict"):
                from .web_image import BODY_LIMIT
                limit=BODY_LIMIT
            if not 1<=length<=limit or self.headers.get("Transfer-Encoding") or self.headers.get_content_type()!="application/json":
                raise ValueError("这份选择太大或格式不正确。")
            raw=self.rfile.read(length)
            if len(raw)!=length:
                raise ValueError("选择没有完整到达，请重新核对。")
            def unique(pairs):
                result={}
                for k,v in pairs:
                    if k in result:
                        raise ValueError("同一个选择重复出现，请重新核对。")
                    result[k]=v
                return result
            data=json.loads(raw,object_pairs_hook=unique)
            if self.path=="/api/model-download":self.download(data);return
            self.json(200,self.server.desk.act(self.path.removeprefix("/api/"),data))
        except PrivateAuditError as exc:
            self.json(409,{"error":str(exc)})
        except (ValueError,TypeError,KeyError,UnicodeError,RecursionError,OSError,sqlite3.Error):
            if self.path=="/api/source-prepare":
                self.json(409,{"error":"这次资料准备没有完成。请核对当前选择、原档或网络，再重新查看；不会自动重试或训练。"})
            elif self.path in ("/api/private-import","/api/private-roles","/api/private-audit","/api/private-plan"):
                self.json(409,{"error":"未保存这次选择。请核对当前版本、UTF-8 CSV表头和列用途；不会训练或传到外部。"})
            elif self.path=="/api/measurement-run":
                self.json(409,{"error":"没有交付测量模型。请核对原表、原 ZIP、全部真实答案和当前已核对的方案；本次不会自动重试或覆盖原文件。"})
            elif self.path in ("/api/measurement-header","/api/measurement-plan","/api/measurement-export","/api/measurement-check"):
                self.json(409,{"error":"未完成测量核对。请确认当前想法、未填答案的原表、列用途和三批数量，或原 ZIP 与只填写答案的记录表。不得改动原值、行号或列名。没有训练或覆盖文件。"})
            elif self.path=="/api/success-conditions":
                self.json(409,{"error":"这次条件尚未保存。请核对当前想法、原条件和数值；选择资料后不会更改本次的成功条件，也不会自动训练。"})
            elif self.path=="/api/collection-template":
                self.json(409,{"error":"没有生成空表格。请确认当前想法，列名以文字或数字开头、不重复，并为每列选择符合任务的用途。没有保存数据或训练。"})
            elif self.path=="/api/starter-prepare":
                self.json(409,{"error":"未能核对这份练习数据。请确认当前想法、示例选择以及原档或已安装示例数据的指纹。不会自动下载、保存或训练。"})
            elif self.path in ("/api/private-forecast-preview","/api/private-forecast-predict"):
                self.json(409,{"error":"没有完成预测。请核对时间在原记录之后、符合原间隔，并且所需的过去观测真实齐全、单位一致。只支持一次向前预测，不会递归猜测或重训。"})
            elif self.path=="/api/private-table-predict":
                self.json(409,{"error":"未完成判断。请核对当前模型、原资料列名及顺序、数值与类别类型、相同单位，以及是否重复使用了旧记录。没有重新训练。"})
            elif self.path=="/api/private-text-predict":
                self.json(409,{"error":"未完成判断。请核对仍是同一份本地模型，文字非空、不重复、未参与先前试验，并在数量与长度限制内。没有重新训练。"})
            elif self.path=="/api/private-image-predict":
                self.json(409,{"error":"未完成判断。请核对仍是当前模型、图片符合已约定的尺寸和颜色，并且不是之前核对过的图片或彼此像素重复的图片。没有重新训练。"})
            elif self.path=="/api/private-image-run":
                self.json(409,{"error":"这次训练未能交付结果。请核对图片、方案和每类训练数量；不会自动重试。现有文件不会被覆盖。"})
            elif self.path=="/api/private-image-plan":
                self.json(409,{"error":"未生成方案。请核对是否还是同一批图片、重复和冲突的处理方式、每类可用图片数、输入尺寸及颜色。训练至少需要每类 8 张，另留验证和复核各至少 2 张。没有训练。"})
            elif self.path=="/api/private-image-check":
                self.json(409,{"error":"未完成核对。请确认当前想法未改变、已安装 images 支持、图片是单帧不透明 PNG/JPEG 且未超过限制；类别名称须全部填写且不同，或全部留空。也可能有另一份图片正在核对；没有开始训练。"})
            elif self.path=="/api/discuss-reply":
                self.json(409,{"error":"这句话还没有保存。请核对当前问题，或者把补充写得短一点；不会自动重试。"})
            elif self.path=="/api/model-download":
                self.json(409,{"error":"没有生成下载。请核对当前试验或模型文件，不会重新训练或覆盖原文件。"})
            elif self.path in ("/api/trial-run","/api/private-run"):
                self.json(409,{"error":"这次训练确认没有完成或已被记录。请重新查看研究桌；不会自动重复提交。"})
            elif self.path=="/api/trial-plan":
                self.json(409,{"error":"方案尚未保存。请核对样本数量、时间范围或当前版本，再重新查看。不会开始训练。"})
            else:
                self.json(409,{"error":"这次选择没有保存。先刷新研究桌，核对当前内容再继续。"})


def launch(path,port=0,*,discussion_backend=None,discussion_model=None,trust_local_discussion=False,discussion_threads=2):
    discussion=configured_paths(discussion_backend,discussion_model,trust_local_discussion,discussion_threads)
    with DeskServer(path,port,discussion) as server:
        print(f"TrialPlot 研究桌 · {server.origin}",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

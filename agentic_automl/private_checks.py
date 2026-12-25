"""Read-only native checks and an explicit budget for the current private CSV."""
from contextlib import closing
import json
from pathlib import Path
import re
import secrets
import tempfile

from .idea_revision import _hex_digest, _open
from .numeric_run import _decode_json
from .private_csv import _current_idea, _digest, _snapshot

MAX_RECORD=256*1024
SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_private_check_v1 (
 singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 idea_revision TEXT NOT NULL,
 private_revision TEXT NOT NULL,
 audit_revision TEXT NOT NULL,
 audit_sha256 TEXT NOT NULL,
 audit BLOB NOT NULL,
 plan_revision TEXT,
 plan_sha256 TEXT,
 plan BLOB
)"""


class PrivateAuditError(ValueError):
    """A safe, actionable explanation without data-row values."""


def _friendly(exc):
    # Native diagnostics may mention names or contents. Only preserve a
    # numeric record location and a deliberately small reason vocabulary.
    msg=str(exc).lower()
    m=re.search(r"(?:line|data record) (\d+)",msg)
    location=f"第 {m[1]} 行附近：" if m else ""
    if "repeated time label" in msg:return location+"同一时间有多条记录，请先核对这是不是一条时间序列。"
    if "boundary" in msg or "boundaries" in msg or "validation must begin" in msg or "time labels" in msg:
        return "请核对时间格式、间隔和两个按时间排序的边界。没有删除任何记录。"
    if "multiple sources" in msg:
        return "相同文字出现在多个收集来源。请核对来源，或明确同意从本次方案排除整个重复组。"
    if "repeated normalized texts" in msg:
        return "有统一格式后相同的重复文字。先核对含义，或选择每个答案一致的重复组只留一条。"
    if "same" in msg and ("answer" in msg or "measurement" in msg) or "repeated" in msg or "conflict" in msg:
        return location+"记录的输入重复或相同输入对应不同答案，请先核对重复测量和分组。"
    if "group" in msg and ("split" in msg or "few" in msg or "at least" in msg):
        return "当前分组不足以完整划分三批记录。请确认同一对象的记录，并补充独立样本。"
    if "category" in msg or "categories" in msg or "class" in msg or "too few" in msg or "at least" in msg:
        return location+"答案种类或可用记录数量不够。请核对答案列和各类样本数量。"
    if "lag" in msg:return "请核对历史观测步数，填入实际能及时取得的早期观测。"
    if "utc" in msg or "minute" in msg or "time" in msg:
        return location+"时间格式或间隔不适用。请核对当地时间或 UTC 的选择。"
    return location+"记录格式、缺失值或数据类型不符合所选列用途。请核对原表格；没有自动删除记录或开始训练。"


def _checked_json(raw,sha):
    if not isinstance(raw,bytes) or not 1<=len(raw)<=MAX_RECORD or not _hex_digest(sha) or _digest(raw)!=sha:
        raise ValueError("saved check or plan changed")
    return _decode_json(raw,max_bytes=MAX_RECORD)


def _encode(value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if len(raw)>MAX_RECORD:raise ValueError("local record exceeds its size limit")
    return raw


def _row(db,rev,card):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_private_check_v1'").fetchone():
        return None
    row=db.execute("SELECT idea_revision,private_revision,audit_revision,audit_sha256,length(audit),plan_revision,plan_sha256,length(plan) FROM trialplot_private_check_v1 WHERE singleton=1").fetchone()
    if row is None or row[:2]!=(rev,card["private_revision"]):return None
    _,_,at,ash,asz,pt,psh,psz=row
    if not _hex_digest(at) or type(asz) is not int or not 1<=asz<=MAX_RECORD:
        raise ValueError("saved check is invalid")
    if (pt is None)!=(psh is None) or (pt is None)!=(psz is None) or (pt is not None and
            (not _hex_digest(pt) or type(psz) is not int or not 1<=psz<=MAX_RECORD)):
        raise ValueError("saved trial proposal is invalid")
    a,p=db.execute("SELECT audit,plan FROM trialplot_private_check_v1 WHERE singleton=1").fetchone()
    audit=_checked_json(a,ash)
    keys={"idea_revision":rev,"private_revision":card["private_revision"],"kind":card["kind"],
          "csv_sha256":card["csv_sha256"],"roles_sha256":card["roles_sha256"]}
    if any(audit.get(k)!=v for k,v in keys.items()) or audit.get("state")!="private_data_checked":
        raise ValueError("saved check belongs to a different selection")
    plan=None
    if pt is not None:
        plan=_checked_json(p,psh)
        if (plan.get("state")!="private_plan_not_started" or plan.get("audit_sha256")!=ash
                or plan.get("audit_revision")!=at or plan.get("private_revision")!=card["private_revision"]
                or plan.get("kind")!=card["kind"]):
            raise ValueError("saved plan belongs to a different selection")
    return dict(audit_revision=at,audit_sha256=ash,audit=audit,plan_revision=pt,plan_sha256=psh,plan=plan)


def _summary(audit):
    n=audit["native"];kind=audit["kind"]
    if kind=="text-classification":
        return dict(rows=n["records"],known_answers=n["known_answers"],blank_answers=n["blank_answers"],
            classes=n["answer_categories"],smallest_category_records=n["smallest_category_records"],
            exact_text=n["exact_text"],normalized_text=n["normalized_text"],source_count=n["source_count"],
            source_partitions=n["source_partitions"],choices=audit["choices"],audit_only=True)
    if kind=="table-classification":
        warnings={}
        for key,value in n.get("feature_check",{}).items():
            if key=="constant_training_pool_columns":warnings[key]=value
            elif isinstance(value,dict) and "count" in value:
                warnings[key]={"count":value["count"],"positions":value.get("first_input_column_positions",[])}
        return dict(rows=n["rows"],duplicates_removed=n["duplicates_removed"],classes=n["classes"],
            training_pool=n["training_pool"],validation=n["validation_rows"],review=n["test_rows"],
            min_budget=n["training_label_budget"]["min"],max_budget=n["training_label_budget"]["max"],
            split_sha256=n["csv_split_sha256"],warnings=warnings)
    if kind=="numeric-prediction":
        return dict(rows=n["records"],training_pool=n["training_pool_records"],validation=n["validation_records"],
            review=n["review_records"],min_budget=8,max_budget=n["training_pool_records"],split_sha256=n["split_sha256"],
            groups_per_partition=n["groups_per_partition"])
    p=n["partitions"]
    return dict(rows=n["records"],training_pool=p["training_pool"]["eligible_records"],
        validation=p["validation"]["eligible_records"],review=p["review"]["eligible_records"],
        missing_history=n["records_missing_any_lag"],unrecorded_slots=n["unrecorded_slots"],
        split_sha256=n["eligible_partition_sha256"],choices=audit["choices"])


def read_private_trial(db,rev,card):
    saved=_row(db,rev,card)
    if saved is None:return None
    return dict(audit_revision=saved["audit_revision"],audit_sha256=saved["audit_sha256"],
        audit=_summary(saved["audit"]),plan_revision=saved["plan_revision"],plan_sha256=saved["plan_sha256"],
        plan=saved["plan"])


def _current(db,revision,private_revision):
    rev,idea=_current_idea(db,revision)
    card,raw=_snapshot(db,rev,idea)
    from .desk_source import _saved_source
    public,_=_saved_source(db,rev,idea)
    if public or card is None or card["private_revision"]!=private_revision or not card["roles"]:
        raise ValueError("review the current private CSV roles")
    return rev,card,raw


def _native(card,raw,choices):
    roles=card["roles"];kind=card["kind"]
    answer=next(k for k,v in roles.items() if v=="answer")
    group=next((k for k,v in roles.items() if v=="group"),None)
    inputs=[k for k in card["columns"] if roles[k] in ("number","category")]
    categories=[k for k in card["columns"] if roles[k]=="category"]
    ignored=[k for k in card["columns"] if roles[k]=="ignore"]
    if kind=="rolling-forecast":
        if not isinstance(choices,dict) or set(choices)!={"time_basis","step_minutes","validation_start","review_start","lag_steps"}:
            raise ValueError("explicitly specify time grid, boundaries and previous observations")
        if not isinstance(choices["lag_steps"],list):raise ValueError("explicitly choose past observations")
    elif kind=="text-classification":
        if (not isinstance(choices,dict) or set(choices)!={"text_policy","review_source"}
                or choices["text_policy"] not in ("verbatim","normalized")):
            raise ValueError("choose whether to retain original text and whether to reserve a separate collection")
        source=next((k for k,v in roles.items() if v=="source"),None)
        review=choices["review_source"]
        if review is not None and (source is None or not isinstance(review,str) or not review.strip()
                or len(review)>256 or "\x00" in review):
            raise ValueError("name an existing collection for reserved review")
    elif choices!={}:raise ValueError("this table check does not accept unrelated choices")
    with tempfile.TemporaryDirectory(prefix="trialplot-private-check-") as td:
        csv_path=Path(td)/"data.csv";csv_path.write_bytes(raw)
        try:
            if kind=="table-classification":
                from .core import check_csv
                n=check_csv(csv_path,answer,group_column=group,categorical_columns=categories,
                            ignored_columns=ignored,pin_snapshot=True,seed=17)
                if n["csv_snapshot_sha256"]!=card["csv_sha256"] or n["input_columns"]!=inputs:
                    raise ValueError("native record differs")
            elif kind=="text-classification":
                from .text_check import check_text_data
                n=check_text_data(csv_path,next(k for k,v in roles.items() if v=="text"),answer,
                    source_column=source,**choices)
                if n["csv_sha256"]!=card["csv_sha256"]:raise ValueError("native record differs")
            elif kind=="numeric-prediction":
                from .numeric_trial import check_numeric_target
                n=check_numeric_target(csv_path,answer,inputs,group=group,seed=17)
                if n["csv_sha256"]!=card["csv_sha256"]:raise ValueError("native record differs")
            else:
                from .forecast_check import check_forecast_data
                time=next(k for k,v in roles.items() if v=="time")
                n=check_forecast_data(csv_path,time,answer,**choices)
                if n["csv_sha256"]!=card["csv_sha256"]:raise ValueError("native record differs")
                if any(n["partitions"][x]["eligible_records"]<m for x,m in (("training_pool",8),("validation",4),("review",4))):
                    raise PrivateAuditError("所选时间范围与早期观测留下的可用记录太少（训练至少8条，另外两批各至少4条）。请核对边界与历史要求。")
        except PrivateAuditError:raise
        except (ValueError,TypeError,OverflowError) as exc:raise PrivateAuditError(_friendly(exc)) from None
    return n


def save_private_audit(path,*,revision,private_revision,previous_audit,previous_plan,choices):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,card,raw=_current(db,revision,private_revision)
        old=_row(db,rev,card)
        if (old["audit_revision"] if old else None)!=previous_audit or (old["plan_revision"] if old else None)!=previous_plan:raise ValueError("the check or proposal changed")
    n=_native(card,raw,choices)
    audit=dict(state="private_data_checked",idea_revision=rev,private_revision=private_revision,
        csv_sha256=card["csv_sha256"],roles_sha256=card["roles_sha256"],kind=card["kind"],choices=choices,native=n)
    encoded=_encode(audit)
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,latest,current_raw=_current(db,revision,private_revision)
        now=_row(db,rev,latest)
        if (latest!=card or current_raw!=raw or (now["audit_revision"] if now else None)!=previous_audit
                or (now["plan_revision"] if now else None)!=previous_plan):
            raise ValueError("source or check changed during inspection")
        from .private_execute import _execution
        if _execution(db,previous_plan) is not None:raise ValueError("proposal already submitted")
        db.execute(SCHEMA)
        db.execute("INSERT OR REPLACE INTO trialplot_private_check_v1 VALUES(1,?,?,?,?,?,NULL,NULL,NULL)",
                   (rev,private_revision,secrets.token_hex(32),_digest(encoded),encoded))


def _text_plan(card,raw,audit,choices):
    from .text_trial import prepare_text_trial
    from .text_run import MAX_RUN_CHARS
    from collections import defaultdict
    import random
    required={"validation_per_category","review_per_category","training_per_category",
              "one_per_normalized_group","exclude_cross_source_repeats"}
    if not isinstance(choices,dict) or set(choices)!=required:
        raise ValueError("choose all counts and repeat decisions explicitly")
    budget=choices["training_per_category"]
    if type(budget) is not int or not 8<=budget<=20000:
        raise ValueError("choose at least eight training texts per category")
    if audit.get("blank_answers"):
        raise PrivateAuditError("还有未填写的答案；先补齐答案，再拟分批方案。不会猜测或删除记录。")
    if audit["normalized_text"]["groups_with_conflicting_known_answers"]:
        raise PrivateAuditError("统一格式后相同文字有不同答案；请先核对这些答案，不会自动删掉冲突记录。")
    with tempfile.TemporaryDirectory(prefix="trialplot-private-text-plan-") as td:
        fp=Path(td)/"data.csv";fp.write_bytes(raw)
        try:
            draft,rows,parts,_=prepare_text_trial(fp,audit,seed=17,**{k:v for k,v in choices.items() if k!="training_per_category"})
        except (ValueError,TypeError,OverflowError) as exc:
            raise PrivateAuditError(_friendly(exc)) from None
    p=draft["partitions"]["training_pool"]
    if budget>p["smallest_category_records"]:
        raise PrivateAuditError("最少的一个类别只有 "+str(p["smallest_category_records"])+" 条可用于学习的文字。请选择更小的数量或补充记录。")
    # Keep the plan feasible under the same native recipe character bound;
    # reproduce its fit-only sampling without fitting or retaining raw inputs.
    pools=defaultdict(list)
    for i in parts["training_pool"]:pools[rows[i][2]].append(i)
    if any(len(label)>256 for label in pools):
        raise PrivateAuditError("答案类别名称最长支持256个字符，请先核对答案列。")
    rng=random.Random(draft["seed"])
    fit=sorted(i for label in sorted(pools) for i in rng.sample(pools[label],budget))
    ix=0 if audit["text_policy"]=="verbatim" else 1
    if sum(len(rows[i][ix]) for i in fit+parts["validation"]+parts["review"])>MAX_RUN_CHARS:
        raise PrivateAuditError("这次拟定的文字处理量超过本地200万字符上限，请减少学习或比较数量。")
    # prepare_text_trial checks exact snapshot/draft and records split SHA.
    if draft["audit"]["csv_sha256"]!=card["csv_sha256"]:raise ValueError("native text data changed")
    return draft,len(fit)


def save_private_plan(path,*,revision,private_revision,audit_revision,previous_plan,choices):
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,card,raw=_current(db,revision,private_revision)
        saved=_row(db,rev,card)
        if not saved or saved["audit_revision"]!=audit_revision or saved["plan_revision"]!=previous_plan:
            raise ValueError("the local check or proposal changed")
        from .private_execute import _execution
        if _execution(db,previous_plan) is not None:raise ValueError("proposal already submitted")
        a=_summary(saved["audit"])
        if card["kind"]=="text-classification":
            native,budget=_text_plan(card,raw,saved["audit"]["native"],choices)
            p=native["partitions"]
            plan=dict(state="private_plan_not_started",private_revision=private_revision,audit_revision=audit_revision,
                audit_sha256=saved["audit_sha256"],kind=card["kind"],training=budget,
                validation=p["validation"]["records"],review=p["review"]["records"],choices=choices,
                native=native)
            encoded=_encode(plan)
            db.execute("UPDATE trialplot_private_check_v1 SET plan_revision=?,plan_sha256=?,plan=? WHERE singleton=1",
                       (secrets.token_hex(32),_digest(encoded),encoded))
            return
        if card["kind"]=="rolling-forecast":
            if not isinstance(choices,dict) or set(choices)!={"use_all_eligible_history"} or choices["use_all_eligible_history"] is not True:
                raise ValueError("explicitly choose all eligible earlier records")
            budget=a["training_pool"]
        else:
            budget=choices.get("budget") if isinstance(choices,dict) else None
            required={"budget","warnings_reviewed"} if a.get("warnings") else {"budget"}
            if (not isinstance(choices,dict) or set(choices)!=required or type(budget) is not int
                    or not a["min_budget"]<=budget<=a["max_budget"]
                    or (a.get("warnings") and choices["warnings_reviewed"] is not True)):
                raise ValueError("choose a budget within the inspected range")
        plan=dict(state="private_plan_not_started",private_revision=private_revision,audit_revision=audit_revision,
                  audit_sha256=saved["audit_sha256"],kind=card["kind"],training=budget,
                  validation=a["validation"],review=a["review"],choices=choices)
        encoded=_encode(plan)
        db.execute("UPDATE trialplot_private_check_v1 SET plan_revision=?,plan_sha256=?,plan=? WHERE singleton=1",
                   (secrets.token_hex(32),_digest(encoded),encoded))

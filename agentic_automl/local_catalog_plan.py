"""A bounded local model proposal for an explicitly selected offline dataset."""
import hashlib
import json
from .discussion import _local_reply, PREFIX
from .options import CATALOG_DESCRIPTIONS, STRATEGIES, OFFLINE_DATASETS


def _unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise ValueError("repeated field")
        result[k]=v
    return result


def propose_local_catalog(goal,dataset,backend,model,*,reply=_local_reply):
    if dataset not in OFFLINE_DATASETS:
        raise ValueError("select an offline catalog dataset explicitly; no public download is implied")
    if not isinstance(goal,str) or not goal.strip() or len(goal.encode("utf-8"))>2048:
        raise ValueError("write the intended answer in at most 2048 UTF-8 bytes")
    # The model does not choose data, budget, commands or permissions.
    data=json.dumps({"goal":goal,"owner_selected_dataset":dataset,
                     "description":CATALOG_DESCRIPTIONS[dataset]},ensure_ascii=False).replace("<","\\u003c").replace(">","\\u003e")
    system=("You propose a small classification trial. The user has selected a dataset for consideration, "
            "not approved training. If the stated dataset cannot answer the exact goal, return "
            '{"defer":true}. Otherwise choose one approach to label selection: random (control), '
            "entropy (uncertainty), critic (validation-error reweighting). "
            'Return exactly {"strategy":"random"}, {"strategy":"entropy"}, or {"strategy":"critic"}. '
            "Do not select a different dataset, run a command or promise results.")
    prompt=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{data}<|im_end|>\n<|im_start|>assistant\n"+PREFIX
    response,status=reply(backend,model,prompt)
    out=dict(goal_sha256=hashlib.sha256(goal.encode()).hexdigest(),
             dataset=dataset, state="proposal_not_ready",plan=None,model_attempted=True,
             owner_review_required=True,training_permission=False,training_started=False,
             status=status)
    if response is None:
        return out
    try:
        value=json.loads(response,object_pairs_hook=_unique)
        if not isinstance(value,dict):
            raise ValueError
        if set(value)=={"defer"} and value["defer"] is True:
            out.update(state="explore_original_goal",status="model_deferred")
        elif set(value)=={"strategy"} and isinstance(value["strategy"],str) and value["strategy"] in STRATEGIES:
            out.update(state="draft_not_started",status="valid_proposal",
                       plan={"dataset":dataset,"strategy":value["strategy"]})
        else:
            raise ValueError
    except (ValueError,TypeError,RecursionError):
        out["status"]="invalid_proposal"
    return out

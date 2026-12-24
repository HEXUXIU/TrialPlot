"""Explicit recording-category trial proposal; no fitting or audio output."""
from collections import Counter, defaultdict
import hashlib
import json
import random

from .audio_check import MAX_AUDIO_ROWS, prepare_audio_audit
from .numeric_run import MAX_DRAFT_BYTES, _read_json, _same_json

AUDIT_FIELDS=("audio_column","target_column","source_column","validation_source","review_source")
SETTINGS=("fit_per_category","validation_per_category","fit_balance","recipe_menu","seed")
MENUS={"compact":("mfcc-logistic","mfcc-rbf"),
       "compare":("envelope-logistic","envelope-rbf","logmel-logistic","logmel-rbf","mfcc-logistic","mfcc-rbf")}


def select(rows, indices, per_category, labels, seed, by_source=False):
    sources=sorted({rows[i][3] for i in indices}) if by_source else [None]
    if not sources or per_category%len(sources):
        raise ValueError("equal-source fitting needs a label count divisible by the number of fitting sources")
    per_group=per_category//len(sources)
    groups=defaultdict(list)
    for i in indices:
        groups[(rows[i][2],rows[i][3] if by_source else None)].append(i)
    rng=random.Random(seed)
    selected=[]
    for label in sorted(labels):
        for source in sources:
            eligible=list(groups[label,source])
            if len(eligible)<per_group:
                raise ValueError("the chosen fitting or validation scope cannot supply that many recordings per category and chosen grouping")
            rng.shuffle(eligible)
            selected.extend(eligible[:per_group])
    return sorted(selected)


def prepare_audio_trial(path,root,audit,*,fit_per_category,validation_per_category,fit_balance,recipe_menu,seed=17,capture_pcm=False):
    if (not isinstance(audit,dict) or audit.get("state")!="audio_data_checked_not_started"
            or any(k not in audit for k in AUDIT_FIELDS)):
        raise ValueError("use a saved check-audio-data audit")
    if type(fit_per_category) is not int or not 8<=fit_per_category<=MAX_AUDIO_ROWS:
        raise ValueError("choose at least eight fitting recordings per category")
    if type(validation_per_category) is not int or not 2<=validation_per_category<=MAX_AUDIO_ROWS:
        raise ValueError("choose at least two validation recordings per category")
    if fit_balance not in ("category","category-and-source"):
        raise ValueError("choose equal category counts, or equal category and source counts")
    if not isinstance(recipe_menu,str) or recipe_menu not in MENUS:
        raise ValueError("choose compact or compare recipe menu")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("choose an integer seed from 0 to 4294967295")
    report,rows=prepare_audio_audit(path,root,audit["audio_column"],audit["target_column"],
        source_column=audit["source_column"],validation_source=audit["validation_source"],review_source=audit["review_source"],capture_pcm=capture_pcm)
    if not _same_json(report,audit):
        raise ValueError("CSV, recording bytes or source choices changed; review a fresh check")
    if report["status"]!="checked":
        raise ValueError("resolve repeated, conflicting, constant or missing-category recordings before drafting")
    if report["blank_answers"]:
        raise ValueError("complete the blank answers before drafting a labelled recording trial")
    v,r=report["validation_source"],report["review_source"]
    if v is None or r is None:
        raise ValueError("agree on separate validation and review recording sources before drafting")
    labels={row[2] for row in rows}
    if not 2<=len(labels)<=32:
        raise ValueError("the bounded recording trial supports two to 32 categories")
    pool=[i for i,row in enumerate(rows) if row[3] not in (v,r)]
    val_pool=[i for i,row in enumerate(rows) if row[3]==v]
    review=[i for i,row in enumerate(rows) if row[3]==r]
    if min(Counter(rows[i][2] for i in review).values())<2:
        raise ValueError("the reserved review source needs at least two recordings per category")
    fit=select(rows,pool,fit_per_category,labels,seed,fit_balance=="category-and-source")
    val=select(rows,val_pool,validation_per_category,labels,seed+2**32)
    parts={"fit":fit,"validation":val,"review":review}
    def counts(ids):
        return {"records":len(ids),"categories":len({rows[i][2] for i in ids}),
                "smallest_category_records":min(Counter(rows[i][2] for i in ids).values()),
                "records_per_source_sorted":sorted(Counter(rows[i][3] for i in ids).values())}
    settings=dict(zip(SETTINGS,(fit_per_category,validation_per_category,fit_balance,recipe_menu,seed)))
    draft={"state":"audio_draft_not_started","audit":report,"settings":settings,
           "partitions":{k:counts(ids) for k,ids in parts.items()},
           "partition_sha256":hashlib.sha256(json.dumps(parts,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
           "unused_fitting_records":len(pool)-len(fit),"unused_validation_records":len(val_pool)-len(val),
           "proposed_recipes":list(MENUS[recipe_menu]),"proposed_candidate_fits":len(MENUS[recipe_menu]),
           "training_started":False,"owner_confirmation_required":True,
           "note":"Explicit recording source choices; all reserved review recordings stay in review. "
                  "The compact menu uses pooled spectral cosine features; compare adds time-envelope and log-mel views. "
                  "Every view removes offset and normalizes gain, includes duration, and discards information. "
                  "No feature extraction, training, playback or conversion was performed. "
                  "Known answers are used for balanced sampling, not active label acquisition. "
                  "No claim of independence, accuracy, or training permission."}
    if len(json.dumps(draft,indent=2,ensure_ascii=False).encode())+1>MAX_DRAFT_BYTES:
        raise ValueError("draft exceeds local JSON size limit; shorten choices or scope")
    return draft,rows,parts


def draft_audio(path,root,audit_path,**kwargs):
    return prepare_audio_trial(path,root,_read_json(audit_path),**kwargs)[0]


def checked_audio_draft(path,root,draft_path,*,capture_pcm=False):
    draft=_read_json(draft_path)
    settings=draft.get("settings")
    if (draft.get("state")!="audio_draft_not_started" or not isinstance(settings,dict)
            or set(settings)!=set(SETTINGS) or not isinstance(draft.get("audit"),dict)):
        raise ValueError("use a saved draft-audio proposal")
    result,rows,parts=prepare_audio_trial(path,root,draft["audit"],capture_pcm=capture_pcm,**settings)
    if not _same_json(result,draft):
        raise ValueError("draft contents or partitions changed; review a fresh draft")
    return result,rows,parts

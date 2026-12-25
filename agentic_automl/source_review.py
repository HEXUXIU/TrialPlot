"""One-question-at-a-time, explicit source suitability discussion.

A snapshot identifies the human-reviewed draft; it is not authentication
of the person's decision or a semantic oracle.
"""
from .public_data import candidate, _digest, _local
from .numeric_run import _decode_json, _same_json

CHECKS=("inputs","answer","evaluation")
CHOICES=("unknown","yes","no")
MAX_REVIEW_BYTES=64*1024
QUESTIONS={
 "en":{
    "inputs":"Will your model receive the same kinds of measurements as this source?",
    "answer":"Is this source's recorded answer the exact thing you want to predict?",
    "evaluation":"Can these records support the kind of check you need, given the source limitations?",
 },
 "zh":{
    "inputs":"你打算交给模型的资料，和这份记录里的测量内容一样吗？",
    "answer":"这份资料已有的答案，就是你真正想预测的那件事吗？",
    "evaluation":"考虑这份资料的局限，它能支持你需要的验证吗？",
 }
}
LABELS={"en":{"unknown":"Not decided","yes":"Yes","no":"No"},
        "zh":{"unknown":"还没想好","yes":"是","no":"不是"}}


def draft_source_review(goal,source,target,*,inputs="unknown",answer="unknown",
                        evaluation="unknown",language="en"):
    if not isinstance(goal,str) or not goal.strip() or len(goal.encode("utf-8"))>4096:
        raise ValueError("write the original research idea in at most 4096 UTF-8 bytes")
    if not isinstance(language,str) or language not in QUESTIONS:
        raise ValueError("choose en or zh")
    if not isinstance(source,str) or not isinstance(target,str):
        raise ValueError("choose a reviewed source and answer")
    c=candidate(source,target)
    decisions=dict(inputs=inputs,answer=answer,evaluation=evaluation)
    if any(not isinstance(v,str) or v not in CHOICES for v in decisions.values()):
        raise ValueError("choose yes, no, or unknown for each question")
    mismatch=[k for k in CHECKS if decisions[k]=="no"]
    pending=next((k for k in CHECKS if decisions[k]=="unknown"),None)
    question=None
    if mismatch:
        state="source_does_not_match"
        note=("原来的研究问题不变。可以继续讨论其他资料；若想做相关小研究，请另外保存想法。"
              if language=="zh" else "Keep the original idea. Discuss other sources, or save any related exploration as a separate idea.")
    elif pending:
        state="source_discussion_open"
        question={"field":pending,"question":QUESTIONS[language][pending],
                  "choices":[{"value":v,"label":LABELS[language][v]} for v in ("yes","no","unknown")]}
        note=("只讨论这一件事。还没选定资料，不会下载或训练。"
              if language=="zh" else "Discuss this one point. No source has been accepted for preparation or training.")
    else:
        state="source_review_ready"
        note=("这份草稿记录你的明确选择，仍需单独确认准备资料；不表示资料一定合适，也不表示同意训练。"
              if language=="zh" else "The draft records the stated choices. Preparation still needs explicit confirmation; suitability and permission to train are not guaranteed.")
    return dict(state=state,goal=goal,goal_sha256=_digest(goal.encode("utf-8")),
                source_candidate=c,choices=decisions,language=language,question=question,
                mismatches=mismatch,owner_review_required=True,downloaded=False,
                training_permission=False,training_started=False,note=note)


def verified_source_review(raw,*,require_ready=False):
    draft=_decode_json(raw,max_bytes=MAX_REVIEW_BYTES)
    c=draft.get("source_candidate")
    choices=draft.get("choices")
    if not isinstance(c,dict) or not isinstance(choices,dict) or set(choices)!=set(CHECKS):
        raise ValueError("use the exact source discussion draft")
    rebuilt=draft_source_review(draft.get("goal"),c.get("source"),c.get("answer_column"),
                                **choices,language=draft.get("language"))
    if not _same_json(draft,rebuilt):
        raise ValueError("source discussion changed; review the current goal and candidate")
    if require_ready and rebuilt["state"]!="source_review_ready":
        raise ValueError("source discussion is unresolved or does not match the original goal; no preparation started")
    return rebuilt


def prepare_reviewed_public_data(review_path,output,*,confirmed_review_sha256,
                                 allow_public_data=False,source_file=None):
    from .public_data import prepare_public_data
    raw=_local(review_path,MAX_REVIEW_BYTES)
    if _digest(raw)!=confirmed_review_sha256:
        raise ValueError("source discussion changed; confirm the current review before preparing")
    review=verified_source_review(raw,require_ready=True)
    c=review["source_candidate"]
    return prepare_public_data(c["source"],c["answer_column"],output,
                               confirmed_candidate_sha256=c["candidate_sha256"],
                               allow_public_data=allow_public_data,source_file=source_file,
                               review_raw=raw)

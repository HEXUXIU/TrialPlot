"""Read-only coordinator handoff: an exact reviewed idea, not training permission."""
import hashlib
import importlib
import os
import stat
import sys

from .bounded_io import read_bounded
from .doctor import diagnose_workflow
from .intent import draft_intent
from .numeric_run import _decode_json, _same_json

MAX_INTENT_BYTES = 128 * 1024


def _read_intent(path):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError("choose a regular saved idea draft")
            return read_bounded(f, MAX_INTENT_BYTES, "saved idea draft exceeds 128 KiB")
    except OSError:
        raise ValueError("could not read the chosen idea draft") from None


def _verified_intent(raw, language):
    draft = _decode_json(raw, max_bytes=MAX_INTENT_BYTES)
    proposed = draft.get("proposed")
    if not isinstance(proposed, dict):
        raise ValueError("use a saved draft-intent result")
    args = (draft.get("goal"), proposed.get("answer_kind"), proposed.get("input_kind"),
            proposed.get("forecast_horizon"), proposed.get("past_observations"))
    kwargs = dict(pause=draft.get("state")=="intent_paused",
                  audio_scope=proposed.get("audio_scope","unknown"),
                  numeric_answers=proposed.get("numeric_answers","unknown"))
    if (args[1:3]==("number","table") and "numeric_answers" not in proposed):
        raise ValueError("older numerical idea draft needs review: clarify which answers are already measured before preparing a new handoff")
    try:
        # Accept either original display language; reconstruct the contract
        # exactly, never trust a pasted route, command, or authorization bit.
        if not any(_same_json(draft,draft_intent(*args,lang,**kwargs))
                   for lang in ("en","zh")):
            raise ValueError("idea draft does not match its proposed choices")
        return draft_intent(*args,language,**kwargs)
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError("use an unchanged draft-intent result; review any revised idea") from None


def _environment(workflow, language):
    return diagnose_workflow(sys.version_info, importlib.import_module, workflow, language=language)


def prepare_handoff(raw, confirmed_sha256=None, *, language="en", environment=_environment):
    if language not in ("en","zh"):
        raise ValueError("choose en or zh")
    draft = _verified_intent(raw,language)
    fingerprint=hashlib.sha256(raw).hexdigest()
    zh=language=="zh"
    out=dict(intent_sha256=fingerprint, state=None, route=draft["route"],
             question=None, next_read_only_check=None, environment_checked=False,
             environment=None, training_started=False, training_permission=False,
             sample_review_required=True)
    state=draft["state"]
    if state=="intent_paused":
        out.update(state="paused",message="想法留在这里，等你回来。" if zh else "Your idea can wait here.")
    elif state=="research_only":
        out.update(state="research_open",message=draft["reason"])
    elif state=="needs_clarification":
        out.update(state="discussion_open",question=draft["question"],
                   message="可以继续聊，也可以先留着。" if zh else "Continue talking it through, or leave it for later.")
    elif confirmed_sha256 is None:
        out.update(state="idea_review_needed",message=("先核对想要的答案和模型能看到的信息；不用现在决定。"
                                                       if zh else "Review the intended answer and available information first. No need to decide now."))
    elif confirmed_sha256!=fingerprint:
        out.update(state="idea_changed",message=("想法草稿变了，之前的确认不再适用。保留新草稿，等你核对。"
                                                 if zh else "The idea draft changed; keep the new version for review. The earlier confirmation does not apply."))
    else:
        env=environment(draft["route"],language)
        # The coordinator executes only this scoped diagnostic. A result is
        # a suggestion for the next review, never an executable command.
        if env.get("workflow")!=draft["route"] or env.get("training_started") is not False:
            raise ValueError("workflow diagnostic does not match the reviewed idea")
        out.update(environment_checked=True,environment=env)
        if env.get("state")=="workflow_checks_passed":
            if env.get("next_read_only_check")!=draft["next_read_only_check"]:
                raise ValueError("workflow diagnostic proposed a different check")
            out.update(state="sample_review_needed",next_read_only_check=draft["next_read_only_check"],
                       message=env["next_step"])
        else:
            out.update(state="environment_needs_attention",message=env["next_step"])
    return out


def handoff_from_file(path, confirmed_sha256=None, *, language="en"):
    return prepare_handoff(_read_intent(path),confirmed_sha256,language=language)

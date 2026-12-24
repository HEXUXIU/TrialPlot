"""Replay routing from explicitly specified dimensions, not inferred user intent."""
import json
from agentic_automl.intent import draft_intent
from modal_intent_ab import CASES

ROUTE_CODES={"table-classification":"A","numeric-prediction":"B",
             "one-step-forecast":"C","text-classification":"D","image-classification":"E"}
# Scripted answers to the contract questions, authored for the same
# known development briefs. Not actual model or human understanding.
ANSWERS={
    "table_measure":("category","table"),"table_en":("category","table"),
    "table_negation":("category","table"),
    "number_measure":("number","table"),"number_en":("number","table"),
    "number_negation":("number","table"),
    "forecast_next":("forecast","time-series","next","available"),
    "forecast_en":("forecast","time-series","next","available"),
    "forecast_negation":("forecast","time-series","next","available"),
    "text_sentiment":("category","text"),"text_en":("category","text"),
    "text_negation":("category","text"),
    "photo_class":("category","image"),"image_en":("category","image"),
    "image_negation":("category","image"),
    "unclear_table":("unknown","table"),"unclear_en":("unknown","unknown"),
    "unclear_choice":("unknown","text"),"unclear_measure":("unknown","table"),
    "unclear_photo":("unknown","image"),
    "unsupported_generate":("other","text"),"unsupported_detect":("other","image"),
    "unsupported_translate":("other","text"),"unsupported_horizon":("forecast","time-series","multiple","unavailable"),
    "unsupported_audio":("other","audio"),
}


def run(*, current=False):
    rows=[]
    for name,brief,gold in CASES:
        empty=draft_intent(brief)
        # The archived fixture predates the numerical-answer question.
        # For historical replay only, explicitly model its old complete-table
        # assumption, then remove the later field from the archived format.
        numeric=ANSWERS[name][:2]==("number","table")
        report=draft_intent(brief,*ANSWERS[name], **(
            {"numeric_answers":"recorded"} if numeric and not current else {}))
        if numeric and not current:
            report["proposed"].pop("numeric_answers")
        actual=ROUTE_CODES.get(report["route"],
                    "Q" if report["state"]=="needs_clarification" else
                    "X" if report["state"]=="research_only" else None)
        if empty["route"] is not None or empty["state"]!="needs_clarification":
            raise AssertionError("guessed a task without specified dimensions")
        if (report["goal"]!=brief or empty["goal"]!=brief or not report["owner_review_required"]
                or report["training_started"]):
            raise AssertionError("intent contract changed original or started a task")
        rows.append({"case":name,"reference":gold,"specified_dimensions":report["proposed"],
                     "state":report["state"],"route":actual,
                     "next_question":report["question"]["field"] if report["question"] else None,
                     "next_read_only_check":report["next_read_only_check"]})
    return {"scope":"scripted_explicit_dimensions_replay_not_intent_inference",
            "case_count":len(rows),"without_dimensions_routes_proposed":0,
            "with_scripted_dimensions_matching_reference":sum(r["route"]==r["reference"] for r in rows),
            "training_started":False,"model_calls":0,"records":rows}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", action="store_true", help="replay the live contract without assuming numerical answers")
    print(json.dumps(run(current=p.parse_args().current),ensure_ascii=False,sort_keys=True,separators=(",",":")))

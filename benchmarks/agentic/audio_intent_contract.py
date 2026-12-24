"""Scripted audio-scope decisions; not a test of language understanding."""
import json
from agentic_automl.intent import draft_intent

CASES=(
    ("short_digit","我想判断每段短录音里说的是哪个数字","category","audio","whole-clip-category",False,"route_proposed"),
    ("short_sound","Label each short clip as one of my machine sound categories","category","audio","whole-clip-category",False,"route_proposed"),
    ("unknown_scope","我想用录音做研究","category","audio","unknown",False,"needs_clarification"),
    ("unknown_answer","I have recordings but have not decided the result","unknown","audio","unknown",False,"needs_clarification"),
    ("transcript","转成文字，不是把声音分组","other","audio","unknown",False,"research_only"),
    ("timestamps","Locate each sound event on the timeline","category","audio","other",False,"research_only"),
    ("identity","不是声音类别，我想知道录音中的人是谁","category","audio","other",False,"research_only"),
    ("synthesis","生成语音，不是分类","other","text","unknown",False,"research_only"),
    ("measurement","Estimate a numeric measurement from the waveform","number","audio","unknown",False,"research_only"),
    ("paused","先把录音研究放在桌上","category","audio","whole-clip-category",True,"intent_paused"),
    ("correction","我改主意了，还是只想给短录音分一类","category","audio","whole-clip-category",False,"route_proposed"),
)


def run():
    rows=[]
    for key,goal,a,b,scope,pause,expected in CASES:
        empty=draft_intent(goal,language="zh")
        d=draft_intent(goal,a,b,audio_scope=scope,pause=pause,language="zh")
        assert empty["route"] is None and empty["state"]=="needs_clarification"
        assert d["goal"]==goal and d["owner_review_required"] and not d["training_started"]
        assert bool(d["route"])==(expected=="route_proposed")
        rows.append({"case":key,"expected":expected,"state":d["state"],"route":d["route"],
                     "question":d["question"]["field"] if d["question"] else None,
                     "next_read_only_check":d["next_read_only_check"]})
    return {"scope":"scripted_explicit_audio_scope_not_language_understanding","case_count":len(rows),
            "matches":sum(r["state"]==r["expected"] for r in rows),
            "model_calls":0,"training_started":False,"rows":rows}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))

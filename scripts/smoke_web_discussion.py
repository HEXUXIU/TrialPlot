"""Real installed loopback discussion with a trusted local Qwen3 checkpoint.
No web calls, no file intake or training permission, no mocked model output.
"""
import argparse,hashlib,json,tempfile,time
from pathlib import Path
from smoke_web_plan_routes import LocalDesk

def main(python,backend,model,multi_turn=False):
    with tempfile.TemporaryDirectory(prefix="trialplot-local-discussion-http-") as td:
        root=Path(td)
        options=("--discussion-backend",str(backend.resolve()),"--discussion-model",str(model.resolve()),"--trust-local-discussion","--discussion-threads","2")
        desk=LocalDesk(python,root,options)
        try:
            state=desk.request("GET","/api/desk")
            assert state["discussion"]["configured"] is True and state["discussion"]["state"]=="not_requested"
            goal="我想根据每小时的河水水位，预测明天是否容易发生洪水。"
            s=desk.request("POST","/api/idea",{"revision":None,"goal":goal})
            rev=s["revision"];q=s["question"]
            assert s["discussion"]["state"]=="not_requested" and q["field"]=="answer_kind"
            desk.request("POST","/api/discuss",{"revision":rev,"model":"/arbitrary/path"},status=409)
            started=time.perf_counter()
            turns=["我关心未来24小时内超过警戒线的概率，而不是明天固定时点的水位。","而且历史记录缺了几天，我想先讨论怎样界定数据范围。暂时不要决定方案。"]
            def wait_note():
                for _ in range(170):
                    x=desk.request("GET","/api/desk")
                    if x["discussion"]["state"]!="submitted":break
                    time.sleep(1)
                assert x["discussion"]["state"] in ("complete","unavailable"),x["discussion"]
                assert x["question"]==q and x["idea"]["goal"]==goal and not x["training_started"] and not x["training_permission"]
                return x
            if multi_turn:
                for i,owner in enumerate(turns):
                    req=dict(revision=rev,expected_turn=i,text=owner)
                    s=desk.request("POST","/api/discuss-reply",req)
                    desk.request("POST","/api/discuss-reply",req,status=409)
                    s=wait_note()
                    assert [t["user_text"] for t in s["discussion"]["turns"]]==turns[:i+1]
            else:
                s=desk.request("POST","/api/discuss",{"revision":rev})
                assert s["discussion"]["state"] in ("submitted","complete","unavailable")
                desk.request("POST","/api/discuss",{"revision":rev},status=409)
                s=wait_note()
            assert "backend" not in s["discussion"] and "model" not in s["discussion"]
            result=s["discussion"]
            elapsed=time.perf_counter()-started
        finally:desk.close()
        desk=LocalDesk(python,root,options)
        try:
            s=desk.request("GET","/api/desk");assert s["discussion"]==result
            s=desk.request("POST","/api/answer",{"revision":rev,"field":"answer_kind","value":"forecast"})
            assert s["revision"]!=rev and s["discussion"]["state"]=="not_requested" and s["question"]["field"]=="input_kind"
            desk.request("POST","/api/discuss",{"revision":rev},status=409)
            if multi_turn:
                assert [n["user_text"] for n in s["discussion"]["owner_notes"]]==turns
                assert s["discussion"]["turns"]==[] and s["discussion"].get("suggestion") is None
                s=desk.request("POST","/api/idea",{"revision":s["revision"],"goal":"另一个完全不同的想法"})
                assert s["discussion"]["owner_notes"]==[]
            assert not list(root.rglob("*.joblib"))
        finally:desk.close()
        h=hashlib.sha256()
        with model.open("rb") as f:
            for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
        model_sha=h.hexdigest()
        return dict(receipt=result,elapsed_seconds=elapsed,multi_turn=multi_turn,model_bytes=model.stat().st_size,model_sha256=model_sha,
                    fixed_question_unchanged=True,goal_unchanged=True,duplicate_rejected=True,old_revision_rejected=True,
                    survived_restart=True,no_training=True,actual_model_attempted=True,historical_notes_restored=multi_turn,unrelated_goal_hides_history=multi_turn)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--python",required=True);p.add_argument("--backend",type=Path,required=True);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--multi-turn",action="store_true");a=p.parse_args();print(json.dumps(main(a.python,a.backend,a.model,a.multi_turn),ensure_ascii=False,indent=2))

"""Read-only intent contract: explicit answers, no keyword inference or training."""
import hashlib

ANSWER_KINDS=("category","number","forecast","other","unknown")
INPUT_KINDS=("table","text","image","time-series","audio","other","unknown")
HORIZONS=("next","multiple","unknown")
PAST=("available","unavailable","unknown")
AUDIO_SCOPES=("whole-clip-category","other","unknown")
NUMERIC_ANSWERS=("recorded","blank","planned","mixed","supplement","supplement-planned","unknown")
NUMERIC_ROUTES={
    "recorded":("numeric-prediction","check-numeric-target"),
    "blank":("numeric-measurements","plan-numeric-measurements"),
    "planned":("numeric-measurement-resume","check-numeric-measurement-answers"),
    "supplement":("numeric-supplement","plan-numeric-supplement"),
    "supplement-planned":("numeric-supplement-resume","check-numeric-supplement-answers"),
}
ROUTES={
    ("category","table"):("table-classification","check-csv"),
    ("number","table"):("numeric-prediction","check-numeric-target"),
    ("category","text"):("text-classification","check-text-data"),
    ("category","image"):("image-classification","check-image-data"),
    ("category","audio"):("audio-classification","check-audio-data"),
    ("forecast","time-series"):("one-step-forecast","check-forecast-data"),
}
QUESTIONS={
    "answer_kind":{
        "en":("What would a useful answer look like?",("A category","A number","A future observation","Something else","Not sure yet")),
        "zh":("你希望模型最后给出什么样的答案？",("判断属于哪一类","给出一个数值","预测未来观测","别的想法","还没想定")),
        "values":ANSWER_KINDS,
    },
    "input_kind":{
        "en":("What information would be available when it gives that answer?",("Table measurements","Text","A picture","Earlier time-series readings","Audio","Something else","Not sure yet")),
        "zh":("模型给出答案时，手里有什么信息？",("表格里的测量值","一段文字","一张图片","按时间记录的历史观测","一段音频","其他","还没想定")),
        "values":INPUT_KINDS,
    },
    "numeric_answers":{
        "en":("Which numerical answers are ready?",
              ("The table already has all numerical answers","All answers are still blank","I have an earlier TrialPlot measurement plan","A mixture of known and blank answers; discuss how to use them","Use existing answers for fitting only and plan new measurements","I have an earlier supplemental measurement plan","Not sure yet")),
        "zh":("你手头的测量答案，现在记录到哪一步了？",
              ("这张表已有完整的数值答案","有测量输入，答案还全是空白","已有试田的测量方案，想接着做","部分答案已有，先聊聊怎么用","同意旧答案只供模型学习，拟定补测方案","已有补测方案，想接着做","还没想定")),
        "values":NUMERIC_ANSWERS,
    },
    "forecast_horizon":{
        "en":("Do you need just the next reading, or a sequence further into the future?",("Next reading","A longer sequence","Not sure yet")),
        "zh":("只预测下一次观测，还是未来的一整段变化？",("下一次观测","未来一整段","还没想定")),
        "values":HORIZONS,
    },
    "audio_scope":{
        "en":("For each short recording, do you need one sound category, or a different kind of answer?",
              ("One sound category per recording, not a person's identity","Something else, such as words or where a sound occurs","Not sure yet")),
        "zh":("对每段短录音，你是想判断它属于哪一类声音，还是想得到其他答案？",
              ("每段录音判断一个声音类别，不识别个人身份","其他，例如转成文字或找出声音出现的位置","还没想定")),
        "values":AUDIO_SCOPES,
    },
    "past_observations":{
        "en":("Will the earlier actual readings be available at prediction time?",("Yes","No","Not sure yet")),
        "zh":("每次预测时，之前的真实观测会拿得到吗？",("会","不会","还没想定")),
        "values":PAST,
    },
}


def _question(field,language):
    q=QUESTIONS[field]
    title,labels=q[language]
    return {"field":field,"question":title,"choices":[{"value":v,"label":label}
             for v,label in zip(q["values"],labels)]}


def draft_intent(goal,answer_kind="unknown",input_kind="unknown",
                 forecast_horizon="unknown",past_observations="unknown",language="en",pause=False,*,audio_scope="unknown",numeric_answers="unknown"):
    """Map only specified goal dimensions to a candidate next read-only check.

    Specifying dimensions is not proof of owner agreement. Nothing here
    reads a data file, selects a dataset, fits a model or authorizes a run.
    """
    if type(pause) is not bool:
        raise ValueError("pause must be explicit")
    if not isinstance(goal,str) or not goal.strip() or len(goal.encode("utf-8"))>16384:
        raise ValueError("write your idea in at most 16384 UTF-8 bytes")
    for value,allowed in ((answer_kind,ANSWER_KINDS),(input_kind,INPUT_KINDS),
                          (forecast_horizon,HORIZONS),(past_observations,PAST),(language,("en","zh")),(audio_scope,AUDIO_SCOPES),(numeric_answers,NUMERIC_ANSWERS)):
        if value not in allowed:
            raise ValueError("choose an explicit supported intent answer or unknown")
    if answer_kind!="forecast" and (forecast_horizon!="unknown" or past_observations!="unknown"):
        raise ValueError("forecast details require the forecast answer kind; clarify the intended answer first")
    if (answer_kind,input_kind)!=("category","audio") and audio_scope!="unknown":
        raise ValueError("recording scope details require the audio category answer; clarify the intended answer first")
    if (answer_kind,input_kind)!=("number","table") and numeric_answers!="unknown":
        raise ValueError("numerical answer availability requires a numerical table idea")
    # Do not parse or reinterpret the user's language. The proposed dimensions
    # come from discussion and can be corrected before any action.
    draft={"state":"intent_draft_not_started","goal":goal,
           "goal_sha256":hashlib.sha256(goal.encode("utf-8")).hexdigest(),
           "proposed":{"answer_kind":answer_kind,"input_kind":input_kind,
                       "forecast_horizon":forecast_horizon,"past_observations":past_observations},
           "route":None,"next_read_only_check":None,"question":None,
           "owner_review_required":True,"training_started":False,
           "note":("Proposed answers only. Review the original idea and choices with the person before further work. "
                   "No file opened, no model fitted, no training permission. Goal text may be private." if language=="en" else
                   "这里只记录待确认的想法。先与用户核对原话和选择；未读取文件、未训练，也不代表获准训练。原话可能包含隐私。")}
    # Keep unrelated existing draft structures byte-identical. A recording
    # scope is only meaningful after the audio/category proposal.
    if (answer_kind,input_kind)==("category","audio"):
        draft["proposed"]["audio_scope"]=audio_scope
    if (answer_kind,input_kind)==("number","table"):
        draft["proposed"]["numeric_answers"]=numeric_answers
    def ask(field):
        draft["state"]="needs_clarification"
        draft["question"]=_question(field,language)
        return draft
    def research(reason,en,zh):
        draft["state"]="research_only"
        draft["reason_code"]=reason
        draft["reason"]=en if language=="en" else zh
        return draft
    if pause:
        draft["state"]="intent_paused"
        return draft
    if answer_kind=="unknown":
        return ask("answer_kind")
    if answer_kind=="other":
        return research("answer_outside_local_scope","Keep this idea open for research; no matching local answer workflow is established.",
                        "保留这个想法继续探索；目前没有与这种答案对应的本地流程。")
    if input_kind=="unknown":
        return ask("input_kind")
    key=(answer_kind,input_kind)
    if key not in ROUTES:
        return research("pair_outside_local_scope","That combination may need a different model. Do not replace the goal with a supported task.",
                        "这种信息和答案的组合可能需要别的模型，不能擅自把它换成当前支持的任务。")
    if answer_kind=="forecast":
        if forecast_horizon=="unknown":
            return ask("forecast_horizon")
        if forecast_horizon=="multiple":
            return research("longer_horizon","The current local forecast predicts one next reading, not a whole future sequence.",
                            "现有本地预测只支持下一次观测，还不能保证未来一整段的变化。")
        if past_observations=="unknown":
            return ask("past_observations")
        if past_observations=="unavailable":
            return research("past_unavailable","The local next-reading workflow requires the actual earlier readings. Keep the original goal for exploration.",
                            "现有下一次观测预测需要之前的真实观测；保留原目标，另行探索。")
    if key==("category","audio"):
        if audio_scope=="unknown":
            return ask("audio_scope")
        if audio_scope=="other":
            return research("audio_scope_outside_local_scope",
                            "Keep exploring the original recording idea. The local workflow only assigns one sound category to a short recording.",
                            "保留原本的录音想法继续探索。目前本地流程只支持判断每段短录音属于哪一类声音。")
        draft["scope_note"]=("This proposes a bounded short-recording classifier, not speech transcription, locating sounds or identifying a person. "
                             "Agree on actual recording conditions and desired categories before checking any files."
                             if language=="en" else
                             "这里只提出短录音的声音分类方案，不是语音转文字、定位声音或识别个人身份。先一起确认录音条件和希望判断的类别，再检查文件。")
    if key==("number","table"):
        if numeric_answers=="unknown":
            return ask("numeric_answers")
        if numeric_answers=="mixed":
            return research("mixed_numeric_answers_need_review",
                            "Keep the recorded answers. Discuss the missing observations and a new evaluation plan; the current blank-table planner cannot safely repartition this mixed table.",
                            "先保留已经测出的答案，聊聊缺少哪些测量以及怎么检验结果。当前全空白方案不能安全地重新切分这种混合表。")
        scope={
            "recorded":("Review the numeric columns, units and sample groups before proposing a fitting budget.",
                        "先核对数值列、单位和同组样本，再一起商定拟合预算。"),
            "blank":("Review the candidate inputs, planned answer counts and acquisition approach. No measurement or training starts.",
                     "先核对候选输入、愿意测的数量和选样办法。不会自动测量或训练。"),
            "planned":("Keep the original candidate and plan. Review the answered copy or worksheet before any explicit verified import; do not request the same answers again or repartition.",
                       "保留原候选表和计划。先核对答卷或工作表，再明确确认导入，不重复要答案，也不重新切分。"),
            "supplement":("Use previously recorded answers for fitting only, not independent evaluation. Agree on units, group history and new fitting, selection and review counts before proposing a supplemental plan. No measurements or training start.",
                          "旧答案只供模型学习，不再当作新的独立检查。先讨论原来的使用情况、单位、样本组和愿意补测的数量，再拟新方案；不会自动测量或训练。"),
            "supplement-planned":("Keep the full original mixed table and its supplemental plan. Check the new answer copy without replacing old answers; a blank cell is not a request. No fitting starts.",
                                  "保留完整原混合表和补测计划。先核对新增答卷，不覆盖原答案，也不把其他空白当待办；不会自动训练。"),
        }
        draft["scope_note"]=scope[numeric_answers][1 if language=="zh" else 0]
        draft["state"]="route_proposed"
        draft["route"],draft["next_read_only_check"]=NUMERIC_ROUTES[numeric_answers]
        return draft
    draft["state"]="route_proposed"
    draft["route"],draft["next_read_only_check"]=ROUTES[key]
    return draft

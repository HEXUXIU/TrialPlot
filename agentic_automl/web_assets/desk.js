"use strict";
const token=document.querySelector('meta[name="desk-token"]').content;
const area=document.querySelector("#workspace"), status=document.querySelector("#status"), board=document.querySelector("#board-list");
let state=null,busy=false;
const labels={answer_kind:"想要的答案",input_kind:"模型能看到的信息",forecast_horizon:"预测范围",past_observations:"之前的观测",audio_scope:"录音任务",numeric_answers:"测量答案"};
const values={category:"判断属于哪一类",number:"数值",forecast:"未来观测",table:"表格",text:"文字",image:"图片",audio:"录音","time-series":"历史观测",next:"下一次观测",multiple:"未来一整段",available:"能及时取得",unavailable:"拿不到","whole-clip-category":"整段声音的类别",recorded:"已有数值答案",blank:"尚未测量",planned:"已有测量方案",mixed:"部分已测量",supplement:"补充测量","supplement-planned":"已有补测方案",other:"别的想法",unknown:"还没想定"};
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function button(text,cls,fn){const b=el("button",cls,text);b.type="button";b.addEventListener("click",fn);return b}
function message(text){status.textContent=text;status.hidden=!text}
function lock(on){busy=on;area.setAttribute("aria-busy",String(on));area.querySelectorAll("button").forEach(b=>b.disabled=on)}
async function request(path,payload){
  const method=payload===undefined?"GET":"POST",options={method,headers:{"X-Desk-Token":token}};
  if(payload!==undefined){options.headers["Content-Type"]="application/json";options.body=JSON.stringify(payload)}
  const response=await fetch(path,options),body=await response.json();
  if(!response.ok)throw new Error(body.error||"没有完成这次操作。");return body
}
async function load(){try{state=await request("/api/desk");message("");render()}catch(e){message("暂时无法打开研究桌。请确认本机程序仍在运行，再刷新。");area.replaceChildren(button("重新连接","primary",load));area.setAttribute("aria-busy","false")}}
async function act(action,extra={}){
  if(busy||!state)return;
  lock(true);message("");
  try{state=await request("/api/"+action,{revision:state.revision,...extra});render();const next=area.querySelector("h2,textarea");if(next){if(next.tagName==="H2")next.tabIndex=-1;next.focus({preventScroll:true})}}
  catch(e){message((e.message||"操作未完成")+" 不会自动重试。");lock(false);if(!area.querySelector("#refresh")){const b=button("重新查看研究桌","quiet",load);b.id="refresh";area.append(b)}}
  finally{lock(false)}
}
function drawBoard(){
  const st=state?.state||"empty_desk",confirmed=st==="sample_review_needed";
  const names=["想法","资料与样本","试验与训练","结果与复核"];
  const statuses=[st==="empty_desk"?"还没记录":st==="paused"?"已留在这里":confirmed?"已确认":st==="research_open"?"继续探索":"正在讨论",confirmed?"等待样本核对":"等想法清楚", "尚未开始","尚未开始"];
  board.replaceChildren(...names.map((name,i)=>{const li=el("li",i===(confirmed?1:0)?"current":"");li.append(el("span","step-no",String(i+1).padStart(2,"0")));const d=el("div");d.append(el("span","step-name",name),el("span","step-state",statuses[i]));li.append(d);return li}))
}
function editor(cancel){
  const card=el("form","card");const label=el("label","label","用你自己的话写下想法");label.htmlFor="goal-input";
  const input=el("textarea");input.id="goal-input";input.required=true;input.maxLength=4096;input.placeholder="比如：我想知道，哪种纸片更适合染色……";input.value=state.idea?.goal||"";
  const hint=el("p","small","不用先懂模型或术语。保存后，我们一次只讨论一个问题。");const actions=el("div","actions");
  if(cancel)actions.append(button("取消修改","quiet",render));const save=el("button","primary",cancel?"保存新想法":"把想法留在这里");save.type="submit";actions.append(save);
  card.append(label,input,hint,actions);card.addEventListener("submit",e=>{e.preventDefault();if(input.value.trim())act("idea",{goal:input.value})});return card
}
function render(){
  area.replaceChildren();area.setAttribute("aria-busy","false");drawBoard();
  const idea=state.idea,st=state.state;
  document.querySelector("#desk-heading").textContent=idea?"慢慢把想法变成试验。":"今天，想研究些什么？";
  document.querySelector("#intro").textContent=idea?"你决定方向，我帮你把每个决定留在这里。":"从一个还不成形的想法开始，也很好。";
  if(!idea){area.append(editor(false));return}
  const original=el("div","card"),meta=el("div","goal-meta");meta.append(el("span","small","你的原始想法"),button("修改","quiet",()=>{area.replaceChildren(editor(true));area.querySelector("textarea").focus()}));original.append(meta,el("p","goal",idea.goal));area.append(original);
  const card=el("section","card"),actions=el("div","actions");
  if(st==="paused"){
    card.append(el("h2",null,"想法在这儿等你。"),el("p","small","不用马上做决定。下一次回来，可以接着聊。"));actions.append(button("继续讨论","primary",()=>act("resume")));
  }else if(state.question){
    card.append(el("div","eyebrow","一起确认 · 一个问题"),el("h2",null,state.question.question));
    const choices=el("div","choices");
    state.question.choices.forEach(c=>choices.append(button(c.label,"choice",()=>act("answer",{field:state.question.field,value:c.value}))));
    card.append(choices);actions.append(button("先留在这里","quiet",()=>act("pause")));
  }else if(st==="research_open"){
    card.append(el("h2",null,"这个想法值得保留。"),el("p",null,state.message),el("p","small","这一步不会自动把想法换成别的任务。"));actions.append(button("先留在这里","quiet",()=>act("pause")));
  }else{
    card.append(el("h2",null,st==="sample_review_needed"?"想法已确认":"我们先核对这个想法"));
    const table=el("div","answers");Object.entries(idea.proposed).filter(([,v])=>v!=="unknown").forEach(([k,v])=>{const row=el("div","answer-row");row.append(el("span","small",labels[k]||k),el("b",null,values[v]||v));table.append(row)});
    card.append(table,el("p","small",idea.scope_note||"这是当前拟定的方向，不代表一定能实现。"));
    if(st==="sample_review_needed")card.append(el("p","note","本机环境已核对。下一步是检查资料；目前这个界面还没有接入资料准备。"));
    else if(st==="environment_needs_attention")card.append(el("p","note",state.message));
    else actions.append(button("确认想法","primary",()=>act("confirm")));
    actions.append(button("先留在这里","quiet",()=>act("pause")));
  }
  card.append(actions);area.append(card)
}
load();

"use strict";
const token=document.querySelector('meta[name="desk-token"]').content;
const area=document.querySelector("#workspace"), status=document.querySelector("#status"), board=document.querySelector("#board-list");
let state=null,busy=false,choosingSource=false,sourceLater=false,editingPlan=false,editingPrivate=false,editingAudit=false,editingPrivatePlan=false,imageStage=0,measurementStage=0;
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
  lock(true);message(action==="source-prepare"?"正在准备这份资料。可以稍后重新查看；不会自动训练。":action==="trial-run"?"正在记录你确认的训练方案。":"");
  try{state=await request("/api/"+action,{revision:state.revision,...extra});choosingSource=false;sourceLater=false;editingPlan=false;editingPrivate=false;editingAudit=false;editingPrivatePlan=false;message("");render();const next=area.querySelector("h2,textarea");if(next){if(next.tagName==="H2")next.tabIndex=-1;next.focus({preventScroll:true})}}
  catch(e){message((e.message||"操作未完成")+" 不会自动重试。");lock(false);if(!area.querySelector("#refresh")){const b=button("重新查看研究桌","quiet",load);b.id="refresh";area.append(b)}}
  finally{lock(false)}
}
function drawBoard(){
  const st=state?.state||"empty_desk",source=state?.current_source?.review,confirmed=st==="sample_review_needed"||!!source||!!state?.private_source,prepared=state?.prepared_data?.state==="prepared_and_verified";
  const names=["想法","资料与样本","试验与训练","结果与复核"];
  const sourceStatus=state?.private_source?(state.private_source.roles?"列用途已确认 · 待检查":"自己的表头 · 待核对"):prepared?"资料已准备":state?.data_preparing?"正在准备资料":source?(source.state==="source_review_ready"?"资料已核对":source.state==="source_does_not_match"?"可以看别的资料":"一起核对资料"):confirmed?"等待样本核对":"等想法清楚";
  const statuses=[st==="empty_desk"?"还没记录":st==="paused"?"已留在这里":confirmed?"已确认":st==="research_open"?"继续探索":"正在讨论",sourceStatus,"尚未开始","尚未开始"];
  const pt=state?.private_source?.trial, privateChecked=!!pt?.audit;
  const ps=pt?.execution?.state||state?.trial_plan?.state;
  if(privateChecked){statuses[1]="实际记录已检查";statuses[2]=pt.plan?"方案已保存 · 未训练":pt.audit.audit_only?"待商定文字方案":"待商定试验方案"}
  if(prepared||pt?.execution)statuses[2]=ps==="run_complete"?"已训练":ps==="run_submitted"?"已确认 · 等待结果":ps==="run_not_verified"?"结果还未核实":ps==="plan_ready_not_started"?"方案已留存 · 未训练":ps?"方案需要核对":"等待试验方案";
  if(ps==="run_complete")statuses[3]="实测结果与本地模型";
  let index=ps==="run_complete"?3:(prepared||privateChecked)?2:confirmed?1:0;
  if(st==="sample_review_needed"&&state.idea?.route==="image-classification"&&imageStage>0){
    statuses[1]="实际图片已核对";index=2;
    statuses[2]=imageStage===1?"等待试验方案":imageStage===2?"方案已核对 · 未训练":imageStage===3?"正在本机训练":"已训练";
    if(imageStage===4){statuses[3]="实测结果与临时模型";index=3}
  }
  if(st==="sample_review_needed"&&["numeric-measurements","numeric-measurement-resume"].includes(state.idea?.route)&&measurementStage){
    statuses[1]=["","原表列名已核对","已安排待测记录","已有部分真实答案","答案已填齐 · 尚未训练","真实答案已核对","真实答案已核对"][measurementStage];index=1;
    statuses[2]="尚未训练";
    if(measurementStage===5){statuses[2]="正在依据原方案训练";index=2}
    if(measurementStage===6){statuses[2]="已训练";statuses[3]="实测结果与临时模型";index=3}
  }
  document.querySelector("#mobile-stage").textContent=String(index+1).padStart(2,"0")+" · "+statuses[index];
  board.replaceChildren(...names.map((name,i)=>{const li=el("li",i===index?"current":"");li.append(el("span","step-no",String(i+1).padStart(2,"0")));const d=el("div");d.append(el("span","step-name",name),el("span","step-state",statuses[i]));li.append(d);return li}))
}
function readinessCard(){
  const card=el("section","card"),fold=el("details","source-detail"),out=el("div","note");out.hidden=true;out.setAttribute("aria-live","polite");
  fold.append(el("summary",null,"先看看这台电脑是否准备好了（可选）"),el("p","small","不用急着配置。这个检查不训练、不安装软件、不读取私有样本或连接网络，也不需要账号。若已指定本地讨论模型，只核对它的文件头。"));
  const check=button("检查本机环境","primary",async()=>{
    if(busy)return;lock(true);out.hidden=true;message("");
    try{
      const r=await request("/api/readiness");
      out.replaceChildren(el("h3",null,r.state==="ready_for_local_checks"?"基本环境已准备好。":"有些功能还需要准备。"),
        el("p","small","你仍然可以先记录自己的想法。环境检查不代表模型已经训练，也不保证未来准确。"));
      for(const w of r.workflows){
        const line=el("div","answer-row");line.append(el("span","small",w.label),el("b",null,w.status==="checked"?"检查通过":w.id==="image"?"图片功能未准备好":"需要配置"));out.append(line);
        if(w.status!=="checked")out.append(el("p","small",w.next_step))
      }
      if(r.python_next_step)out.append(el("p","small",r.python_next_step));
      out.append(el("p","small",r.discussion.next_step));
      const technical=el("details","source-detail");
      technical.append(el("summary",null,"查看详细环境与配置提示"),el("p","small","Python "+r.python+" · TrialPlot "+(r.trialplot_version||"未发现已安装版本")));
      for(const d of [...r.required_dependencies,...(r.optional_image_dependency?[r.optional_image_dependency]:[])]){
        const row=el("div","answer-row");row.append(el("span","small",d.component),el("b",null,d.version||"未安装"));technical.append(row);
        if(d.status!=="available"){const reasons={missing:"未安装",version_not_supported:"版本不在已支持范围",version_mismatch:"实际加载的版本与安装记录不一致",cannot_import:"无法正常加载"};technical.append(el("p","small",(reasons[d.status]||"需要核对")+(d.supported_range?" · 支持："+d.supported_range:"")+"。"+d.next_step))}
      }
      technical.append(el("p","small",r.limit),el("p","small","命令行也可运行：agentic-automl doctor --language zh"));
      out.append(technical);out.hidden=false
    }catch(e){message(e.message)}finally{lock(false)}
  });
  fold.append(check,out);card.append(fold);return card
}
function successLabel(metric){return metric==="balanced_accuracy_percent"?"各类平均正确率":"平均偏差大小"}
function successTarget(c){return (c.metric==="balanced_accuracy_percent"?"各类平均正确率至少 "+c.target+"%":"平均偏差不超过 "+c.target+"（与答案相同单位）")}
function successSummary(){
  const c=state.success_conditions;if(!c)return null;
  const fold=el("details","source-detail");
  if(c.state==="needs_review"){
    fold.append(el("summary",null,"此前的成功条件需要核对"),el("p","small","记录无法验证；不会把它当作已确认的条件。"));return fold
  }
  if(!c.note.trim()&&c.target===null)return null;
  fold.append(el("summary",null,"我希望这次试验做到什么"));
  if(c.note.trim())fold.append(el("p","owner-success-note",c.note));
  if(c.target!==null)fold.append(el("p","small",successTarget(c)));
  fold.append(el("p","small","这是你事先留下的条件，不是系统承诺。选择资料后，本次条件不再改动；新的想法可以重新约定。"));return fold
}
function successEditor(){
  const route=state.idea?.route,c=state.success_conditions;
  if(!["table-classification","text-classification","numeric-prediction","one-step-forecast"].includes(route)
     ||state.state!=="idea_review_needed"||state.current_source||state.private_source||c?.state==="needs_review")return null;
  const classification=["table-classification","text-classification"].includes(route),fold=el("details","source-detail");
  fold.append(el("summary",null,c?"修改这次的成功条件（可选）":"想先说说什么算有帮助？（可选）"),
    el("p","small","不必现在就设指标。可以用自己的话留一个判断标准，等到结果出来再回看。也可以只填下面的数字，或者都不填。"));
  const form=el("form","plan-form"),label=el("label","label","我希望它最后能帮我做到什么"),note=el("textarea","discussion-input");
  label.htmlFor="owner-success-note";note.id=label.htmlFor;note.maxLength=1000;note.value=c?.note||"";note.placeholder="例如：帮我找出值得人工复查的样本……";
  const field=el("label","label",classification?"各类平均正确率至少多少 %（可留空）":"平均偏差最多多少（可留空）"),target=el("input","plan-input");
  field.htmlFor="owner-success-target";target.id=field.htmlFor;target.type="text";target.inputMode="decimal";target.maxLength=24;target.value=c?.target??"";target.placeholder=classification?"例如 90":"例如 2.5";
  form.append(label,note,field,target,el("p","small",classification?"先分别算每一类答对的比例，再对各类取平均，不让样本多的类掩盖少的类。": "用与你的真实答案一致的单位。每次预测偏离真实值多少，再对所有最后检查记录取平均。"),
    el("p","small","选择资料后冻结这次条件。数字只与预留到最后的真实记录比较，不参与选择模型，也不会触发自动重训。你的文字只留在本机研究桌，不加进模型文件。"));
  const actions=el("div","actions"),submit=el("button","primary","把这个条件留在研究桌");submit.type="submit";actions.append(submit);form.append(actions);
  form.addEventListener("submit",e=>{e.preventDefault();act("success-conditions",{previous_token:c?.token||null,note:note.value,target:target.value.trim()||null})});fold.append(form);
  return fold
}
function successResult(){
  const c=state.success_conditions,result=state.success_comparison;
  if(!c)return null;
  if(c.state!=="saved")return el("p","note","事先记录的成功条件未能核验；这次不判断是否达到它。");
  if(c.target===null&&!c.note.trim())return null;
  const pane=el("section","note owner-success-result");pane.append(el("h3",null,"回看你事先定的条件"));
  if(c.note.trim())pane.append(el("p","owner-success-note",c.note));
  if(result?.state==="met"||result?.state==="not_met"){
    pane.append(el("b",null,result.state==="met"?"这批最后检查记录达到了数字条件。":"这批最后检查记录还没有达到数字条件。"),
      el("p","small","事先约定："+successTarget(c)+"；实际"+successLabel(result.metric)+"："+result.actual+(result.metric==="balanced_accuracy_percent"?"%":"")+"。"),
      el("p","small","按原始指标比较，不用显示时的四舍五入值。它不是对新资料的保证，也不会因为没达到就自动重训。"));
  }else if(c.target!==null)pane.append(el("p","small","未得到可核验的同类指标，暂不判断数字条件。"));
  if(c.note.trim())pane.append(el("p","small","文字里说的实际用途仍需你判断；这里不会自动宣称整个想法已经实现。"));
  return pane
}
function editor(cancel){
  const card=el("form","card");const label=el("label","label","用你自己的话写下想法");label.htmlFor="goal-input";
  const input=el("textarea");input.id="goal-input";input.required=true;input.maxLength=4096;input.placeholder="比如：我想知道，哪种纸片更适合染色……";input.value=state.idea?.goal||"";
  const hint=el("p","small","不用先懂模型或术语。保存后，我们一次只讨论一个问题。");const actions=el("div","actions");
  if(cancel)actions.append(button("取消修改","quiet",render));const save=el("button","primary",cancel?"保存新想法":"把想法留在这里");save.type="submit";actions.append(save);
  card.append(label,input,hint,actions);card.addEventListener("submit",e=>{e.preventDefault();if(input.value.trim())act("idea",{goal:input.value})});return card
}
const sourceNames={"raisin":"葡萄干形状与品种","concrete-slump":"混凝土配比试验","building-energy":"建筑能耗模拟","yacht-resistance":"帆船水动力历史试验","seoul-bike-hours":"首尔每小时租车记录"};
const sourceNotes={"raisin":"仅有七项形状测量值，不包含照片，也没有独立果园或收获来源标记。","concrete-slump":"历史材料测量，共103条；不代表独立现场验证。","building-energy":"12种基础建筑形状的模拟结果，不是真实建筑或电费。整组形状分开验证。","yacht-resistance":"22种相关船型、每种14个速度的历史测量；不代表独立海试或新船型。","seoul-bike-hours":"2017—2018年首尔实际租车数，包含零值；不是未满足需求，也不代表其他城市。只有时间与约定的历史观测可用。"};
const targetNames={"Class":"葡萄干品种","SLUMP(cm)":"坍落度（cm）","FLOW(cm)":"流动度（cm）","Compressive Strength (28-day)(Mpa)":"28天抗压强度（MPa）","heating_load":"模拟采暖负荷","cooling_load":"模拟制冷负荷","residuary_resistance_per_displacement":"剩余阻力比","rented_bike_count":"每小时实际租车数"};
const sourceAxes={inputs:"实际可获得的输入",answer:"想预测的答案",evaluation:"验证条件"};
function sourceToken(){return state.current_source?.source_revision||null}
function privateToken(){return state.private_source?.private_revision||null}
function sourceName(c){return sourceNames[c.source]||c.name}
function targetName(c){return targetNames[c.answer_column]||c.answer_column}
function sourceSelect(){
  const card=el("section","card");card.append(el("div","eyebrow","一起找资料 · 待选择"),el("h2",null,"有没有合适的资料？"),el("p","small",state.idea?.route==="text-classification"?"可以先核对自己的文字样本；如果现在没有，也可以看看有明确来源的练习资料。你确认方案后才会在本机训练。":"下面是试田已核验的公开来源，并不表示与你的想法匹配。只选你想看看的一份，不会下载。"));
  card.append(privatePicker());
  if(!state.private_source&&!state.current_source)card.append(collectionCard());
  if(state.idea?.route==="text-classification"&&!state.private_source&&!state.current_source)card.append(textStarter());
  const list=el("div","source-list");
  for(const c of state.source_choices||[]){
    const row=button("","source-option",()=>act("source-select",{source_revision:sourceToken(),private_revision:privateToken(),source:c.source,target:c.answer_column}));
    const lead=el("span","source-lead");lead.append(el("b",null,sourceName(c)),el("span","source-count",c.rows.toLocaleString("zh-CN")+" 条记录"));
    row.append(lead,el("span","source-target","已有答案 · "+targetName(c)),el("span","small",sourceNotes[c.source]||c.limitations));list.append(row)
  }
  card.append(list);
  const a=el("div","actions");
  if(state.current_source||state.private_source)a.append(button("返回当前资料","quiet",()=>{choosingSource=false;render()}));
  a.append(button("暂时没有合适的","quiet",()=>{sourceLater=true;choosingSource=false;render()}));card.append(a);return card
}
function collectionCard(){
  const route=state.idea?.route,table=route==="table-classification"||route==="numeric-prediction";
  const fold=el("details","source-detail");
  if(!table&&!["text-classification","one-step-forecast"].includes(route))return fold;
  fold.append(el("summary",null,"还没有合适的样本？先设计自己的记录表"),
    el("p","small","先想清楚每条记录代表什么，以及模型实际能获得哪些信息。你可以下载只有表头的 CSV，拿去记录真正的样本。不会替你编造答案。"));
  const advice={"table-classification":"比如同一件材料的多次测量，要记录相同的样本分组；答案来自独立核对，不用模型猜。",
    "numeric-prediction":"直接记录测量的真实数值，列名注明单位。若同一对象被反复测量，可记录相同分组。这里用于补充已明确的数值预测方向。",
    "text-classification":"一行是一段真实文字及已核对类别。可记录来源批次，以便以后用没见过的来源复核。",
    "one-step-forecast":"用固定时间间隔记录实际观测，时间格式 YYYY-MM-DDTHH:MM，单位保持一致，不要用估算值填缺失观测。"};
  fold.append(el("p","small",advice[route]));
  const form=el("form","plan-form"),fields=el("div","answers"),rows=[];
  let roles=table?[["number","数字输入"],...(route==="table-classification"?[["category","类别输入"]]:[]),["group","同一来源的分组"]]:route==="text-classification"?[["text","原始文字"],["source","收集批次或来源"]]:[["time","观测时间"]];
  roles=[...roles,["answer","要预测的真实答案"]];
  function add(role){
    const row=el("div","source-detail"),n=rows.length+1,label=el("label","label","第 "+n+" 列的名称"),name=el("input","plan-input");
    name.required=true;name.maxLength=256;label.append(name);
    const purpose=el("label","label","第 "+n+" 列的用途"),select=el("select","plan-input");
    for(const [v,t] of roles){const o=el("option",null,t);o.value=v;select.append(o)}
    select.value=role;purpose.append(select);
    const remove=button("移除第 "+n+" 列","quiet",()=>{rows.splice(rows.findIndex(x=>x.name===name),1);row.remove();renumber()});
    row.append(label,purpose,remove);fields.append(row);rows.push({name,select,label,purpose,remove});
  }
  function renumber(){
    rows.forEach((r,i)=>{r.label.firstChild.textContent="第 "+(i+1)+" 列的名称";r.purpose.firstChild.textContent="第 "+(i+1)+" 列的用途";r.remove.textContent="移除第 "+(i+1)+" 列";r.remove.hidden=rows.length<=2});
    more.hidden=rows.length>=64
  }
  const more=button("再加一列","quiet",()=>{if(rows.length<64)add(roles[0][0]);renumber()});
  add(roles[0][0]);add("answer");renumber();
  const confirm=el("label","plan-check"),check=el("input");check.type="checkbox";check.required=true;
  confirm.append(check,el("span",null,"这些列是我能实际记录的信息；真实答案由我自己的测量或核对获得。"));
  const submit=el("button","primary","下载我确认的空白记录表");submit.type="submit";
  form.append(fields,more,confirm,submit);
  form.addEventListener("submit",async e=>{
    e.preventDefault();if(busy||!check.checked)return;
    const revision=state.revision,items=rows.map(r=>({name:r.name.value,role:r.select.value}));
    lock(true);form.querySelectorAll("input,select").forEach(x=>x.disabled=true);message("");
    try{
      const body=await request("/api/collection-template",{revision,fields:items,confirmed:true}),r=body.collection_template;
      if(body.revision!==revision||r.records!==0||r.training_started!==false)throw new Error("这张表不是已确认的空白表。");
      const bytes=bytesFrom64(r.data_base64),url=URL.createObjectURL(new Blob([bytes],{type:"text/csv;charset=utf-8"}));
      const link=el("a");link.href=url;link.download="trialplot-collection.csv";document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
      message("空白表已准备好。填写真正的样本后，可以从上面的「使用自己的表格」重新选择文件；不会自动训练。")
    }catch(e){message(e.message)}finally{lock(false);form.querySelectorAll("input,select").forEach(x=>x.disabled=false)}
  });
  fold.append(form);return fold
}
async function fileBase64(file){
  const bytes=new Uint8Array(await file.arrayBuffer()),parts=[];
  for(let i=0;i<bytes.length;i+=8192)parts.push(String.fromCharCode(...bytes.subarray(i,i+8192)));
  return btoa(parts.join(""))
}
function starterDetails(c){
  const wrap=el("details","source-detail"),link=el("a",null,"打开官方数据说明");
  link.href=c.official_url;link.target="_blank";link.rel="noopener noreferrer";
  wrap.append(el("summary",null,"来源、许可与指纹"),el("p","small",c.citation),el("p","small",c.doi+" · "+c.license),link,
              el("p","small fingerprint",c.source_sha256),el("p","small",c.hash_scope||"指纹对应官方压缩原档。"));
  return wrap
}
function practiceConsent(){
  const label=el("label","plan-check"),input=el("input");input.type="checkbox";
  label.append(input,el("span",null,"我知道这只是一个练习例子，不代表我的原始研究项目。"));return [label,input]
}
function bytesFrom64(s){return Uint8Array.from(atob(s),x=>x.charCodeAt(0))}
function textStarter(){
  const pane=el("section","source-detail"),c=(state.starter_choices||[]).find(x=>x.id==="sentiment-practice");
  if(!c)return pane;
  const link=el("a",null,"自己下载已核验 UCI 原档");link.href=c.archive_url;link.target="_blank";link.rel="noopener noreferrer";
  const label=el("label","label","选择已下载的英文评论 ZIP 原档"),file=el("input","file-input");file.type="file";file.accept=".zip,application/zip";label.append(file);
  const [consentBox,consent]=practiceConsent(),out=el("div","note");out.hidden=true;out.setAttribute("aria-live","polite");
  const verify=button("只核对这份公开原档","primary",async()=>{
    if(busy)return;
    const selected=file.files[0];if(!consent.checked||!selected||selected.size!==c.source_bytes){message("请确认仅作练习，并选择大小匹配的官方 ZIP 原档。");return}
    lock(true);file.disabled=true;consent.disabled=true;out.hidden=true;message("");
    try{
      const body=await request("/api/starter-prepare",{revision:state.revision,starter:c.id,practice_only:true,content_base64:await fileBase64(selected)}),r=body.starter_prepared;
      if(r.source_sha256!==c.source_sha256||r.training_started!==false)throw new Error("原档来源或状态不一致。");
      out.replaceChildren(el("b",null,"已核对 "+r.records+" 条英文评论，来自 "+r.source_count+" 个来源。"),
        el("p",null,"归一化后有 "+r.normalized_distinct+" 条不同文字；还需要商定怎样处理重复记录和分组。"),
        el("p","small","这个练习的列是：文字、类别、来源；“资料出处”是署名信息，训练时选择忽略。保存示例时，请保留上述许可与署名。并不会把你的原始研究换成这个任务。"),
        button("把这份示例表格留在本机","primary",()=>{
          if(!consent.checked||file.files[0]!==selected){message("请重新核对这份示例。");return}
          importPrivate(new File([bytesFrom64(r.data_base64)],"uci-sentiment-practice.csv",{type:"text/csv"}))
        }));
      out.hidden=false
    }catch(e){message(e.message)}finally{lock(false);file.disabled=false;consent.disabled=false}
  });
  for(const input of [file,consent])input.addEventListener("change",()=>{out.hidden=true;out.replaceChildren()});
  pane.append(el("h3",null,"手头还没有文字样本？"),el("p",null,c.name+" · "+c.rows+" 条"),el("p",null,c.match),el("p","small",c.limits),starterDetails(c),
              el("p","small","试田不会替你下载。可以自己打开官方链接，然后选择那份原档。"),link,label,consentBox,verify,out);return pane
}
function imageStarter(inputs,names){
  const pane=el("section","source-detail"),c=(state.starter_choices||[]).find(x=>x.id==="digits-practice");if(!c)return pane;
  const [box,consent]=practiceConsent(),out=el("div","note");out.hidden=true;
  const verify=button("核对本机手写数字示例","primary",async()=>{
    if(busy)return;
    if(!consent.checked||inputs.length!==2||inputs.some(i=>i.files.length)||names.some(i=>i.value)){
      message("请先确认这是练习例子，并保留两组空的图片和名称。不会覆盖你选的照片或名称。");return
    }
    lock(true);[...inputs,...names].forEach(i=>i.disabled=true);consent.disabled=true;out.hidden=true;message("");
    try{
      const body=await request("/api/starter-prepare",{revision:state.revision,starter:c.id,practice_only:true}),r=body.starter_prepared;
      if(r.source_sha256!==c.source_sha256||r.training_started!==false)throw new Error("示例指纹不一致。");
      out.replaceChildren(el("b",null,"已核验 "+r.records+" 张 8×8 灰度图片。"),
        el("p","small","第 1 类代表 0，第 2 类代表 1，各 20 张；点击下面按钮把练习图片放入两组，仍需按原流程核对、确认方案和训练。"),
        button("把示例放进两组图片","primary",()=>{
          if(!consent.checked||inputs.length!==2||inputs.some(i=>i.files.length)||names.some(i=>i.value)){message("两组已改变，不会覆盖。");return}
          r.groups.forEach((g,i)=>{const transfer=new DataTransfer();g.forEach((v,j)=>transfer.items.add(new File([bytesFrom64(v)],"practice-"+(i+1)+"-"+(j+1)+".png",{type:"image/png"})));inputs[i].files=transfer.files;inputs[i].dispatchEvent(new Event("change",{bubbles:true}))});
          message("已放入本机练习图片。原始想法不变，还没有训练。");
        }));out.hidden=false
    }catch(e){message(e.message)}finally{lock(false);[...inputs,...names].forEach(i=>i.disabled=false);consent.disabled=false}
  });
  consent.addEventListener("change",()=>out.hidden=true);
  pane.append(el("h3",null,"还没有自己的图片？"),el("p",null,c.name+" · "+c.rows+" 张"),el("p",null,c.match),el("p","small",c.limits),
              starterDetails(c),el("p","small","这份小例子随本机机器学习组件提供；先检查真实数据指纹，不会联网。"),box,verify,out);return pane
}
function measurementCard(){
  const card=el("section","card"),route=state.idea.route,revision=state.revision;
  card.append(el("h2",null,"先安排还没有答案的测量"),el("p","small","原表有已知输入，但答案需要真实测量。我们可以先分开安排哪些样本用于学习、比较和最后核对，不需要编造答案。"));
  function fileInput(title,accept){
    const label=el("label","label",title),input=el("input","file-input");input.type="file";input.accept=accept;label.append(input);return [label,input]
  }
  const [candidateLabel,candidate]=fileInput("选择原始未填答案的 CSV",".csv,text/csv");
  card.append(candidateLabel,el("p","small","文件不超过 2 MiB。仅在你点击核对时交给本机，处理完立即清除临时文件，不会上传外部。请一直保留原表。"));
  const draft=el("div","source-detail"),checked=el("div","note");draft.hidden=true;checked.hidden=true;
  const mark=n=>{measurementStage=n;drawBoard()};
  function valid(file,limit=2*1024**2){return file&&file.size>0&&file.size<=limit}
  function setBusy(on){lock(on);for(const input of card.querySelectorAll("input,select"))input.disabled=on}
  async function prepare(){
    if(busy)return;
    const selected=candidate.files[0];if(!valid(selected)){message("先选择不超过 2 MiB 的原始 CSV。");return}
    setBusy(true);draft.hidden=true;checked.hidden=true;mark(0);message("");
    try{
      const bytes=await fileBase64(selected),body=await request("/api/measurement-header",{revision,content_base64:bytes}),r=body.measurement_header;
      const form=el("form","plan-form"),roles=[];
      draft.replaceChildren(el("h3",null,"原表有这些列。"),el("p","small","请选择每列能代表什么。已经存在的输入必须是实际能拿到的数字，答案列应全为空。"));
      for(const [i,name] of r.columns.entries()){
        const label=el("label","label column-label",name),select=el("select","plan-input");select.id="measurement-role-"+i;label.htmlFor=select.id;select.required=true;
        for(const [v,t] of [["","请选择"],["number","已有数字输入"],["answer","尚未测量的真实答案"],["group","同一来源或对象的分组"],["ignore","不用这一列"]]){const o=el("option",null,t);o.value=v;select.append(o)}
        form.append(label,select);roles.push([name,select]);
      }
      const count=(caption,n,min)=>{const l=el("label","label",caption),x=el("input","plan-input");x.type="number";x.min=String(min);x.max="200";x.step="1";x.value=String(n);x.required=true;l.append(x);form.append(l);return x};
      const fit=count("准备多少个答案用于学习？",8,8),validation=count("多少个用于比较方案？",4,4),review=count("多少个留到最后核对？",4,4);
      const acquisitionLabel=el("label","label","学习样本怎样挑？"),acquisition=el("select","plan-input");acquisition.id="measurement-acquisition";acquisitionLabel.htmlFor=acquisition.id;acquisition.required=true;
      for(const [v,t] of [["","请选择"],["uniform","从学习池均匀随机选取"],["representative","优先多覆盖不同的已有数字输入"]]){const o=el("option",null,t);o.value=v;acquisition.append(o)}
      form.append(acquisitionLabel,acquisition,el("p","small","不论哪种方式，比较与最后复核始终分开，不以答案或模型表现挑选。合计最多 200 个待测答案。"));
      function consent(copy){const l=el("label","plan-check"),x=el("input");x.type="checkbox";x.required=true;l.append(x,el("span",null,copy));form.append(l);return x}
      const available=consent("我确认预测时会实际拿得到这些输入。"),grouped=consent("同一对象重复测量时，已经选择其共同分组；若无分组，理解不能验证跨来源效果。");
      const go=el("button","primary","只拟定测量方案");go.type="submit";form.append(go);
      const result=el("div","note");result.hidden=true;result.setAttribute("aria-live","polite");
      form.addEventListener("input",()=>{result.hidden=true;result.replaceChildren();mark(1)});
      form.addEventListener("change",()=>{result.hidden=true;result.replaceChildren();mark(1)});
      form.addEventListener("submit",async e=>{
        e.preventDefault();if(busy||candidate.files[0]!==selected)return;
        const choices={roles:Object.fromEntries(roles.map(([n,x])=>[n,x.value])),fit:Number(fit.value),validation:Number(validation.value),review:Number(review.value),
                       acquisition:acquisition.value,inputs_confirmed:available.checked,groups_confirmed:grouped.checked};
        setBusy(true);result.hidden=true;message("");
        try{
          const plan=(await request("/api/measurement-plan",{revision,content_base64:bytes,candidate_sha256:r.candidate_sha256,choices})).measurement_plan;
          if(plan.training_started!==false)throw new Error("没有核对到未训练的测量方案。");
          result.replaceChildren(el("b",null,"需要真实测量 "+plan.total_requested_answers+" 个答案（原表共 "+plan.candidate_records+" 条）。"));
          for(const [key,caption] of [["fit","用于学习"],["validation","用于比较"],["review","留到最后核对"]]){
            const x=plan.partitions[key];result.append(el("p",null,caption+"："+x.requested_answers+" 个答案 · 预留 "+x.reserved_records+" 条候选记录"))
          }
          result.append(el("p","small","答案仍全为空。这份方案没有训练模型；记录表只列出指定的待测输入，不显示学习或复核角色。"));
          result.append(button("下载这份待测记录表（ZIP）","primary",async()=>{
            if(busy||candidate.files[0]!==selected)return;setBusy(true);message("");
            try{
              const value=(await request("/api/measurement-export",{revision,content_base64:bytes,candidate_sha256:r.candidate_sha256,choices,plan_sha256:plan.plan_sha256})).measurement_export;
              if(value.plan_sha256!==plan.plan_sha256||value.training_started!==false)throw new Error("测量方案已改变。");
              const url=URL.createObjectURL(new Blob([bytesFrom64(value.archive_base64)],{type:"application/zip"})),link=el("a");link.href=url;link.download="trialplot-measurements.zip";document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
              message("记录表已准备好。解压后只填真实答案列，保留原 ZIP 和原表；测量可以慢慢做。")
            }catch(e){message(e.message)}finally{setBusy(false)}
          }));result.hidden=false;mark(2)
        }catch(e){message(e.message)}finally{setBusy(false)}
      });
      draft.append(form,result);draft.hidden=false;mark(1)
    }catch(e){message(e.message)}finally{setBusy(false)}
  }
  if(route==="numeric-measurements")card.append(button("只核对原表列名","primary",prepare),draft);
  const resume=el("details","source-detail");resume.append(el("summary",null,"已经测了一些？核对填写后的记录表"),el("p","small","选择之前下载的完整 ZIP 和已填写的 measurements.csv。保留原测量值、列名与顺序，只填真实答案列；可以只填一部分。"));
  const [archiveLabel,archive]=fileInput("选择此前下载的记录表 ZIP",".zip,application/zip");
  const [sheetLabel,sheet]=fileInput("选择填写过的 measurements.csv",".csv,text/csv");
  const label=el("label","plan-check"),actual=el("input");actual.type="checkbox";label.append(actual,el("span",null,"这些是我实际测量得到的答案，使用和原计划相同的单位，不是猜测或模型估计。"));
  const verify=button("只核对已测量的答案","primary",async()=>{
    if(busy)return;
    const orig=candidate.files[0],zip=archive.files[0],filled=sheet.files[0];
    if(!actual.checked||!valid(orig)||!valid(zip,3*1024**2)||!valid(filled)){message("请确认真实测量，并选择原表、原 ZIP（最多 3 MiB）和填写后的 CSV（最多 2 MiB）。");return}
    setBusy(true);checked.hidden=true;mark(0);message("");
    try{
      const r=(await request("/api/measurement-check",{revision,content_base64:await fileBase64(orig),archive_base64:await fileBase64(zip),sheet_base64:await fileBase64(filled),actual_measurements:true})).measurement_check;
      checked.replaceChildren(el("b",null,"已核对 "+r.total_recorded_answers+" / "+r.total_requested_answers+" 个真实答案记录。"));
      for(const [key,caption] of [["fit","学习"],["validation","比较"],["review","最后核对"]]){
        const x=r.partitions[key];checked.append(el("p",null,caption+"："+x.recorded_answers+" / "+x.requested_answers+" 个；还缺 "+x.missing_record_numbers.length+" 个。"));
        if(x.missing_record_numbers.length){const missing=el("details","source-detail");missing.append(el("summary",null,"查看尚未测量的原始记录编号"),el("p","small",x.missing_record_numbers.join("、")));checked.append(missing)}
      }
      checked.append(el("p","small",r.total_missing_answers?"缺的答案可以留空，下一次再来核对。":"已填齐计划要求的答案。这里只证明记录一致性，不证明测量正确；训练仍需要你单独确认。"));
      checked.hidden=false;mark(r.total_missing_answers?3:4);
      function showModel(run){
        const report=el("section","source-detail");
        report.append(el("h3",null,"测量试验有了结果。"),
          el("p",null,"用了 "+run.training_labels+" 个答案学习，"+run.validation_labels+" 个选择方案，"+run.review_labels+" 个只留到最后核对。没有重新划分记录。"),
          el("p",null,"最后检查的平均偏差："+run.review.mae.toLocaleString("zh-CN",{maximumFractionDigits:4})+"；总猜训练答案中位数的参照："+run.median_reference_review.mae.toLocaleString("zh-CN",{maximumFractionDigits:4})+"（单位与真实答案相同）。"),
          el("p","small","最后核对没有参与选择，不代表未来一定准确。模型可能保留训练派生的信息；ZIP 不包含原表、回答表或复核记录。只加载自己生成且信任的模型。"),
          button("下载我的测量模型（ZIP）","primary",()=>downloadMeasurementModel(run,revision)),
          el("p","small","模型暂存在本机程序内存。下载后可用对应 Python 环境的 predict-numeric 命令；如果关闭本机程序，未下载的模型会丢失。"));
        checked.append(report);mark(6)
      }
      if(r.completed_run)showModel(r.completed_run);
      else if(r.already_trained)checked.append(el("p","small","本次已训练，但原会话模型不再可下载；请使用之前下载的模型。不会重复提交。"));
      else if(r.total_missing_answers===0){
        const fit=button("确认全部真实答案，开始本地训练","primary",async()=>{
          if(busy||candidate.files[0]!==orig||archive.files[0]!==zip||sheet.files[0]!==filled||!actual.checked)return;
          setBusy(true);mark(5);message("");
          try{
            const run=(await request("/api/measurement-run",{revision,content_base64:await fileBase64(orig),archive_base64:await fileBase64(zip),sheet_base64:await fileBase64(filled),
              actual_measurements:true,check_token:r.check_token,check_sha256:r.check_sha256,plan_sha256:r.plan_sha256,answered_csv_sha256:r.answered_csv_sha256,confirmed_training:true})).measurement_run;
            if(run.check_sha256!==r.check_sha256||run.training_started!==true)throw new Error("没有核对到当前训练结果。");
            fit.hidden=true;showModel(run)
          }catch(e){mark(4);message(e.message)}finally{setBusy(false)}
        });
        checked.append(el("p","small","本次只使用原计划指定的三批真实答案。若你关闭页面，计算可能继续，但结果仅保存在本机程序内存。"),fit)
      }
    }catch(e){message(e.message)}finally{setBusy(false)}
  });
  checked.setAttribute("aria-live","polite");resume.append(archiveLabel,sheetLabel,label,verify,checked);if(route==="numeric-measurement-resume")resume.open=true;
  for(const inp of [candidate,archive,sheet,actual])inp.addEventListener("change",()=>{checked.hidden=true;mark(0);if(inp!==actual)actual.checked=false;if(inp===candidate){draft.hidden=true;draft.replaceChildren()}});
  card.append(resume);return card
}
async function downloadMeasurementModel(run,revision){
  if(busy)return;lock(true);message("");
  try{
    const response=await fetch("/api/model-download",{method:"POST",headers:{"X-Desk-Token":token,"Content-Type":"application/json"},
      body:JSON.stringify({revision,measurement_check_sha256:run.check_sha256,bundle_sha256:run.bundle_sha256})});
    if(!response.ok||response.headers.get("Content-Type")!=="application/zip")throw new Error("当前测量模型无法下载，请回看核对结果。");
    const blob=await response.blob();if(blob.size!==run.bundle_bytes)throw new Error("模型文件不完整。");
    const url=URL.createObjectURL(blob),link=el("a");link.href=url;link.download="trialplot-measurement-model.zip";document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)
  }catch(e){message(e.message)}finally{lock(false)}
}
function markImage(stage){imageStage=stage;drawBoard()}
function imageReview(){
  const card=el("section","card"),fields=el("div","choices"),out=el("div","note"),inputs=[];
  const draftArea=el("section","source-detail");draftArea.hidden=true;
  const names=[];
  card.append(el("h2",null,"先看看图片和已有答案"),el("p","small","同一类的图片放在一组。可以给每类取自己的名称，也可以都留空。无需文件夹路径；按下核对才会把照片和名称交给本机程序，不发送到外部。"),fields);
  function add(){
    const label=el("label","label","第 "+(inputs.length+1)+" 类图片"),input=el("input","file-input");
    input.type="file";input.accept="image/png,image/jpeg";input.multiple=true;
    const nameLabel=el("label","label","第 "+(inputs.length+1)+" 类名称（可选）"),name=el("input","plan-input");
    name.type="text";name.maxLength=80;name.placeholder="例如：成熟果实";nameLabel.append(name);
    names.push(name);inputs.push(input);label.append(input);fields.append(nameLabel,label)
  }
  add();add();card.insertBefore(imageStarter(inputs,names),fields);
  const more=button("再加一类","quiet",()=>{if(inputs.length<8){add();out.hidden=true;draftArea.hidden=true;markImage(0)}more.hidden=inputs.length>=8});
  const check=button("只核对这些图片","primary",async()=>{
    if(busy)return;
    const groups=inputs.map(i=>Array.from(i.files)),all=groups.flat();
    if(groups.some(g=>!g.length)||all.length>64||all.some(f=>f.size>2*1024**2)||all.reduce((n,f)=>n+f.size,0)>6*1024**2){message("每类至少选一张；最多 64 张，每张不超过 2 MiB，总共不超过 6 MiB。");return}
    const pickedNames=names.map(i=>i.value),named=pickedNames.some(v=>v!=="");
    if(named&&pickedNames.some(v=>!v.trim())){message("请给每一类取不同的名称，或全部留空。");return}
    const namedFields=named?{class_names:pickedNames}:{};
    const labelFor=i=>"第 "+i+" 类"+(named?" · "+pickedNames[i-1]:"");
    lock(true);[...inputs,...names].forEach(i=>i.disabled=true);out.hidden=true;draftArea.hidden=true;markImage(0);message("");
    try{
      const encoded=[];for(const g of groups){const part=[];for(const f of g)part.push(await fileBase64(f));encoded.push(part)}
      const body=await request("/api/private-image-check",{revision:state.revision,groups:encoded,...namedFields}),r=body.image_audit;
      if(named&&JSON.stringify(r.class_names)!==JSON.stringify(pickedNames))throw new Error("类别名称没有正确核对。");
      out.replaceChildren(el("b",null,"读到了 "+r.records+" 张，分属 "+r.answer_categories+" 类。"),
        el("p",null,"有 "+r.exact_decoded_rgb.repeated_groups+" 组图片像素完全一样，其中 "+r.exact_decoded_rgb.groups_with_conflicting_known_answers+" 组被放进了不同类别。"),
        el("p","small","最小一类有 "+r.smallest_category_records+" 张。这个核对找不出相似照片，也不能判断换个来源后是否还准。没有训练模型。"));out.hidden=false;markImage(1);
      if(named)out.append(el("p","small image-name-line",pickedNames.map((_,i)=>labelFor(i+1)).join("；")));
      const currentReceipt=r.audit_sha256;
      const setup=el("div","choices"),result=el("div","note");result.hidden=true;
      function option(name,choices){
        const label=el("label","label",name),select=el("select","file-input");
        for(const [value,caption] of choices){const o=el("option",null,caption);o.value=value;select.append(o)}
        label.append(select);setup.append(label);return select
      }
      const view=option("模型看什么？",[["","请选择"],["original-rgb","保留彩色（灰度图也可以）"],...(r.image_modes.L===r.records?[["original-gray","只看灰度"]]:[])]);
      const size=option("图片尺寸怎么处理？",[["","请选择"],["original","原始尺寸（同尺寸、最多 4096 像素）"],["28","缩小到 28×28，留边、不裁切"],["32","缩小到 32×32，留边、不裁切"],["64","缩小到 64×64，留边、不裁切"]]);
      function count(name){
        const label=el("label","label",name),input=el("input","file-input");input.type="number";input.min="2";input.max="64";input.step="1";input.value="2";label.append(input);setup.append(label);return input
      }
      const validation=count("每类保留多少张用来选择模型？"),review=count("每类保留多少张作最后复核？");
      function checkbox(copy){const label=el("label","checkline"),input=el("input");input.type="checkbox";label.append(input,document.createTextNode(copy));setup.append(label);return input}
      const repeat=checkbox("同一类里完全相同的图片，只留一张");
      const conflict=checkbox("类别互相矛盾的重复图片，整组都不参与试验；不删除原文件");
      const draftButton=button("只拟定试验方案","primary",async()=>{
        if(busy)return;
        if(!view.value||!size.value||!validation.checkValidity()||!review.checkValidity()||!validation.value||!review.value){message("请选择图片看法、尺寸和每类留出的数量。");return}
        lock(true);[...inputs,...names].forEach(i=>i.disabled=true);setup.querySelectorAll("input,select").forEach(i=>i.disabled=true);result.hidden=true;markImage(1);message("");
        try{
          const fresh=[];for(const inp of inputs){const part=[];for(const f of inp.files)part.push(await fileBase64(f));fresh.push(part)}
          const plan={audit_sha256:currentReceipt,image_view:view.value,fit_square:size.value==="original"?null:Number(size.value),validation_per_category:Number(validation.value),review_per_category:Number(review.value),one_per_pixel_group:repeat.checked,exclude_conflicts:conflict.checked};
          const body=await request("/api/private-image-plan",{revision:state.revision,groups:fresh,plan,...namedFields}),p=body.image_plan;
          result.replaceChildren(el("b",null,"方案已经核对；没有训练。"),el("p",null,"冲突图片不参与："+p.excluded_conflicting_records+" 张；同类重复少用："+p.excluded_repeat_records+" 张。"),el("p","small","最终输入："+p.width+"×"+p.height+"，"+p.channels+" 个颜色通道。"));
          for(const g of p.categories)result.append(el("p",null,labelFor(g.category)+"：训练池 "+g.training_pool+" 张 · 选模型 "+g.validation+" 张 · 最后复核 "+g.review+" 张"));
          result.append(el("p","small","最后复核不用来选择模型。这里随机拆分，不能证明不同来源的照片也准。"));
          const budget=el("input","file-input"),budgetLabel=el("label","label","每类实际用多少张来训练？");
          budget.type="number";budget.min="8";budget.max=String(p.partitions.training_pool.smallest_category_records);budget.step="1";budget.value=budget.max;budgetLabel.append(budget);
          const fitArea=el("section","source-detail"),fitResult=el("div","note");fitResult.hidden=true;let complete=false;
          const fit=button("确认这个方案，开始本地训练","primary",async()=>{
            if(busy||complete)return;
            if(!budget.value||!budget.checkValidity()){message("请选择每类训练图片数量：8 至 "+budget.max+" 张。");return}
            lock(true);[...inputs,...names].forEach(i=>i.disabled=true);setup.querySelectorAll("input,select").forEach(i=>i.disabled=true);budget.disabled=true;message("");fitResult.hidden=true;markImage(3);
            try{
              const selected=[];for(const inp of inputs){const part=[];for(const f of inp.files)part.push(await fileBase64(f));selected.push(part)}
              const body=await request("/api/private-image-run",{revision:state.revision,groups:selected,plan,plan_sha256:p.plan_sha256,training_per_category:Number(budget.value),...namedFields}),r=body.image_run;
              complete=true;markImage(4);
              fitResult.replaceChildren(el("h3",null,"图片试验有了结果。"),el("p",null,"用了 "+r.training_records+" 张训练图片，最后复核答对 "+r.review.correct+" / "+r.review.records+" 张。"),
                el("p","small","总猜第一类的参照：答对 "+r.constant_answer_reference_review.correct+" / "+r.constant_answer_reference_review.records+" 张。复核数据未用于选模型，样本很少时不要把分数当成实际准确率。"),
                el("p","small","模型可能保留从训练图片中记住的信息。只下载到本机；若填写了类别名称，下载包也会包含这些名称。只有你信任的 Joblib 模型才能加载。下载之前请不要更换想法或重新核对图片。"),
                button("下载我的图片模型（ZIP）","primary",()=>downloadImageModel(r)),imagePredictor(r,p));
              fitResult.hidden=false;fit.hidden=true
            }catch(e){markImage(2);message(e.message)}finally{lock(false);[...inputs,...names].forEach(i=>i.disabled=false);setup.querySelectorAll("input,select").forEach(i=>i.disabled=false);budget.disabled=complete}
          });
          fitArea.append(budgetLabel,el("p","small","训练会再次核对原图和已同意的方案。模型 ZIP 暂存于本机程序内存，照片临时读取后删除；刷新前请下载，程序退出会丢失未下载的模型。"),fit,fitResult);result.append(fitArea);result.hidden=false;markImage(2)
        }catch(e){message(e.message)}finally{lock(false);[...inputs,...names].forEach(i=>i.disabled=false);setup.querySelectorAll("input,select").forEach(i=>i.disabled=false)}
      });
      setup.addEventListener("change",()=>{result.hidden=true;markImage(1)});
      draftArea.replaceChildren(el("h3",null,"想试验的话，先商量怎么分图片"),el("p","small","按同一批图片重新核对，只生成方案，不保存照片或模型。至少每类要留下 8 张不同图片用于训练。"),setup,draftButton,result);draftArea.hidden=false
    }catch(e){message(e.message)}finally{lock(false);[...inputs,...names].forEach(i=>i.disabled=false)}
  });
  out.hidden=true;out.setAttribute("aria-live","polite");
  for(const type of ["change","input"])fields.addEventListener(type,()=>{out.hidden=true;draftArea.hidden=true;markImage(0)});
  const actions=el("div","actions");actions.append(more,check);card.append(actions,out,draftArea,el("p","small","最多 8 类、64 张，单张 2 MiB，合计 6 MiB。仅限单帧不透明的 PNG 或 JPEG。文件临时读取后删除，刷新页面不会保留核对结果。"));return card
}
function imagePredictor(r,p){
  const pane=el("section","source-detail"),out=el("div","note"),label=el("label","label","选择没参与过试验的图片（无需答案）"),input=el("input","file-input");
  input.type="file";input.multiple=true;input.accept="image/png,image/jpeg";label.append(input);out.hidden=true;out.setAttribute("aria-live","polite");
  input.addEventListener("change",()=>{out.hidden=true;out.replaceChildren()});
  const go=button("用这份模型判断新图片","primary",async()=>{
    if(busy)return;
    const files=Array.from(input.files);
    if(!files.length||files.length>64||files.some(f=>f.size<1||f.size>2*1024**2)||files.reduce((n,f)=>n+f.size,0)>6*1024**2){
      message("请选择 1 至 64 张不同的新图片，单张不超过 2 MiB，合计不超过 6 MiB。");return
    }
    lock(true);input.disabled=true;out.hidden=true;message("");
    try{
      const images=[];for(const file of files)images.push(await fileBase64(file));
      const body=await request("/api/private-image-predict",{revision:state.revision,image_plan_sha256:r.plan_sha256,bundle_sha256:r.bundle_sha256,images}),result=body.image_prediction;
      if(result.model_sha256!==r.model_sha256||result.retrained!==false||result.records!==files.length)throw new Error("模型或返回数量不一致。");
      out.replaceChildren(el("b",null,"模型给出了 "+result.records+" 个判断。"));
      for(const row of result.predictions){
        const line=el("div","answer-row");line.append(el("span","small","第 "+row.picture+" 张图片"),el("b","image-name-line","第 "+row.category+" 类"+(row.class_name?" · "+row.class_name:"")));out.append(line)
      }
      out.append(el("p","small","按这次所选图片的顺序显示；这是模型的判断，还不知道对不对。没有重新训练。"));out.hidden=false
    }catch(e){message(e.message)}finally{lock(false);input.disabled=false}
  });
  pane.append(el("h3",null,"拿别的图片试试看"),el("p","small","仍然使用这一份模型和约定的图片处理方式："+p.width+"×"+p.height+"，"+p.channels+" 个颜色通道。先选图，再判断。图片只交给本机程序，临时读取后清除；不会显示或发送文件名。"),label,go,out);
  return pane
}
async function downloadImageModel(r){
  if(busy)return;
  lock(true);message("");
  try{
    const response=await fetch("/api/model-download",{method:"POST",headers:{"X-Desk-Token":token,"Content-Type":"application/json"},body:JSON.stringify({revision:state.revision,image_plan_sha256:r.plan_sha256,bundle_sha256:r.bundle_sha256})});
    if(!response.ok)throw new Error((await response.json()).error);
    if(response.headers.get("Content-Type")!=="application/zip")throw new Error("模型文件格式不对。");
    const blob=await response.blob();if(blob.size!==r.bundle_bytes)throw new Error("模型文件不完整。");
    const url=URL.createObjectURL(blob),link=el("a");link.href=url;link.download="trialplot-image-model.zip";document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }catch(e){message(e.message)}finally{lock(false)}
}
function privatePicker(){
  const pane=el("div","private-picker");
  pane.append(el("h3",null,"使用自己的表格"),el("p","small","有自己的测量、记录或实验数据？选一份 UTF-8 CSV（最多 2 MiB）。这一步只预览列名，不检查每行，不训练。完整副本保存在本机研究桌数据库，不传给外部。"));
  if(state.current_source||state.private_source)pane.append(el("p","small","选择新的文件会替换当前资料选择；已生成的原模型文件不会被覆盖。"));
  const label=el("label","label","选择自己的 CSV 文件"),input=el("input","file-input");input.type="file";input.accept=".csv,text/csv";input.id="private-file";label.htmlFor=input.id;
  pane.append(label,input,button("将这份表格留在本机","primary",()=>importPrivate(input.files?.[0])));return pane
}
async function importPrivate(file){
  if(busy||!file){message("先选择自己的 CSV 文件。");return}
  if(file.size<1||file.size>2*1024*1024){message("请选择不超过 2 MiB 的非空 UTF-8 CSV。");return}
  const revision=state.revision,source_revision=sourceToken(),private_revision=privateToken();
  lock(true);message("正在读取本机文件的列名。");
  try{
    const content_base64=await fileBase64(file);lock(false);
    await act("private-import",{revision,source_revision,private_revision,content_base64})
  }catch(e){lock(false);message("没有读到完整文件。请检查文件后再试。")}
}
const roleLabels={answer:"要预测的答案",number:"数字输入",category:"类别输入",group:"同一来源的分组",time:"观测时间",text:"原始文字",source:"收集批次或来源",ignore:"不用这一列"};
function textAuditCard(p){
  const t=p.trial,a=t?.audit,plan=t?.plan,card=el("section","card");
  card.append(el("div","eyebrow","资料与样本 · 文字检查"));
  if(t?.state==="audit_needs_review"){
    card.append(el("h2",null,"原检查需要重新核对。"),button("重新确认列用途","quiet",()=>{editingPrivate=true;render()}));return card
  }
  if(a&&!editingAudit){
    const rows=[["原始记录",a.rows],["已有答案",a.known_answers],["还没有答案",a.blank_answers],["答案类别",a.classes],["最少一类的记录",a.smallest_category_records],
      ["原样不同文字",a.exact_text.distinct_texts],["统一格式后不同文字",a.normalized_text.distinct_texts],["统一格式后重复组",a.normalized_text.repeated_groups],["统一格式后答案冲突组",a.normalized_text.groups_with_conflicting_known_answers]];
    if(a.source_count!==null)rows.push(["收集来源",a.source_count],["来自多个来源的相同文字组",a.normalized_text.groups_in_multiple_sources]);
    if(a.source_partitions)rows.push(["其他来源记录",a.source_partitions.other_sources.records],["保留来源记录",a.source_partitions.reserved_source.records],["统一格式后跨越保留来源的重复组",a.normalized_text.groups_overlapping_reserved_source]);
    const counts=el("div","answers");
    for(const [name,value] of rows){const line=el("div","answer-row");line.append(el("span","small",name),el("b",null,String(value)));counts.append(line)}
    const part=plan?.native?.partitions;
    const blocked=a.blank_answers||a.normalized_text.groups_with_conflicting_known_answers;
    const editAudit=button("修改文字检查选择","quiet",()=>{editingAudit=true;render()});
    if(!blocked&&plan&&!editingPrivatePlan&&part){
      card.append(el("h2",null,"这次文字试验方案已经留存。"),el("p","small","还没有训练。先看这些文字各自用在哪里，再决定要不要开始。"));
      const split=el("dl","text-split");split.id="text-split";
      for(const [label,value] of [["用于学习",plan.training],["比较方案",plan.validation],["最后检查",plan.review]]){
        const cell=el("div");cell.append(el("dt",null,label),el("dd",null,String(value)+" 条"));split.append(cell)
      }
      card.append(split);
      const cross=plan.native.excluded_cross_source_records,repeats=plan.native.excluded_repeat_records;
      if(cross||repeats)card.append(el("p","small","本次不使用："+cross+" 条跨来源重复记录、"+repeats+" 条其他重复记录。原表格不变。"));
      const actions=el("div","actions text-plan-actions");
      actions.append(button("确认自己的方案，开始本地训练","primary",()=>act("private-run",{private_revision:p.private_revision,audit_revision:t.audit_revision,plan_revision:t.plan_revision,plan_sha256:t.plan_sha256})),
        button("修改文字试验方案","quiet",()=>{editingPrivatePlan=true;render()}));card.append(actions);
      const details=el("details","source-detail");details.id="text-check-details";
      details.append(el("summary",null,"查看样本检查明细"),el("p","small","除本次学习用量外，训练池内还有 "+(part.training_pool.records-plan.training)+" 条可用记录。"),counts,editAudit);card.append(details);return card
    }
    card.append(el("h2",null,"文字样本已经检查。"),el("p","small","这些是本机实际记录的数量；检查样本本身不会开始训练。"),counts,
      el("p","note","原表格没有被改动。下面可以商定这一次试验的分批方案。"),editAudit);
    if(blocked){
      card.append(el("p","note",a.blank_answers?"还有没有答案的记录。先补齐这些记录，当前不会拟定训练方案。":"相同文字对应不同答案。先核对这些答案，再拟方案。"));return card
    }
    const form=el("form","plan-form");form.id="private-text-plan-form";card.append(el("h3",null,"这次想用多少文字来学习和检查？"),el("p","small","每个答案类别都使用你明确选择的数量；只比较符合条件的记录。"));
    function field(id,caption,min,value){const label=el("label","label",caption),input=el("input","plan-input");label.htmlFor=id;input.id=id;input.type="number";input.min=String(min);input.max="20000";input.step="1";input.required=true;input.value=value??"";form.append(label,input);return input}
    const c=plan?.choices||{},train=field("private-text-train","每类用于学习的文字数",8,c.training_per_category),val=field("private-text-val","每类用于比较方案的文字数",2,c.validation_per_category);
    const rev=a.source_partitions?null:field("private-text-review","每类用于最后检查的文字数",2,c.review_per_category);
    if(!rev)form.append(el("p","small","最后检查保留你指定来源的全部符合条件记录，不再随机抽取。"));
    function check(id,caption,value){const label=el("label","plan-check"),input=el("input");input.id=id;input.type="checkbox";input.checked=value===true;label.append(input,el("span",null,caption));form.append(label);return input}
    const one=check("private-text-one","如果含义与答案一致，同一重复组只留最早的一条用于本次试验。",c.one_per_normalized_group);
    const cross=check("private-text-cross","相同文字出现在不同来源时，本次试验排除整个重复组，不删除原表格。",c.exclude_cross_source_repeats);
    const actions=el("div","actions");if(editingPrivatePlan)actions.append(button("保留原方案","quiet",()=>{editingPrivatePlan=false;render()}));
    const submit=el("button","primary","留存这份文字试验方案");submit.type="submit";actions.append(submit);form.append(actions);
    form.addEventListener("submit",e=>{e.preventDefault();act("private-plan",{private_revision:p.private_revision,audit_revision:t.audit_revision,previous_plan:t.plan_revision||null,choices:{
      training_per_category:Number(train.value),validation_per_category:Number(val.value),review_per_category:rev?Number(rev.value):null,one_per_normalized_group:one.checked,exclude_cross_source_repeats:cross.checked}})});
    card.append(form);return card
  }
  card.append(el("h2",null,"这些文字，可以怎样比较？"),el("p","small","例如 A 与 a、全角和半角、空格有时代表不同含义。两种重复统计都会显示；你决定实际保留哪种形式。"));
  const form=el("form","plan-form");form.id="private-text-audit-form";
  const label=el("label","label","模型应当看到什么样的文字？"),policy=el("select","plan-input");policy.id="private-text-policy";label.htmlFor=policy.id;policy.required=true;
  for(const [v,t] of [["","请选择"],["verbatim","保留原样，包括大小写和空格"],["normalized","统一全半角、大小写与空白"]]){const o=el("option",null,t);o.value=v;policy.append(o)}
  policy.value=a?.choices?.text_policy||"";form.append(label,policy);
  let source=null;
  if(Object.values(p.roles).includes("source")){
    const l=el("label","label","留出一个完整来源用于最后检查（可留空）");source=el("input","plan-input");source.id="private-text-review-source";source.maxLength=256;source.value=a?.choices?.review_source||"";l.htmlFor=source.id;form.append(l,source,el("p","small","填入你自己表格中的来源值。留空不会自动决定拆分方式。"))
  }
  const actions=el("div","actions");if(editingAudit)actions.append(button("保留原检查","quiet",()=>{editingAudit=false;render()}));
  const submit=el("button","primary","检查我的文字样本");submit.type="submit";actions.append(submit);form.append(actions);
  form.addEventListener("submit",e=>{e.preventDefault();act("private-audit",{private_revision:p.private_revision,previous_audit:t?.audit_revision||null,previous_plan:t?.plan_revision||null,choices:{text_policy:policy.value,review_source:source?.value.trim()||null}})});
  card.append(form);return card
}
function privateAuditCard(p){
  if(p.kind==="text-classification"&&!p.trial?.execution)return textAuditCard(p);
  const t=p.trial, a=t?.audit, plan=t?.plan,forecast=p.kind==="rolling-forecast";
  const card=el("section","card");
  card.append(el("div","eyebrow",t?.execution?.state==="run_complete"?"结果与复核 · 可以带走":t?.execution?.state==="run_submitted"?"试验与训练 · 已确认":a?"试验与训练 · 先商量":"资料与样本 · 实际检查"));
  if(t?.state==="audit_needs_review"){
    card.append(el("h2",null,"原检查需要重新核对。"),el("p","note","旧记录不自动覆盖。你可以重新确认列用途，再检查表格。"),button("重新确认列用途","quiet",()=>{editingPrivate=true;render()}));return card
  }
  if(t?.execution){
    const e=t.execution;
    if(e.state==="run_complete")return resultCard(card,{kind:p.kind,result:e.result,sha256:t.plan_sha256,plan_revision:t.plan_revision},true);
    card.append(el("h2",null,e.state==="run_submitted"?"训练方案已确认。":"这次结果尚未核实。"),
      el("p","note",e.state==="run_submitted"?"本机已记录训练。可以稍后回来查看，不会重复提交；修改资料后旧试验不会是当前结果。":"没有可核验的完整结果。保留记录，不会自动重跑。"),
      button("重新查看进度","quiet",load));return card
  }
  const token={private_revision:p.private_revision,previous_audit:t?.audit_revision||null,previous_plan:t?.plan_revision||null};
  if(!a||editingAudit){
    card.append(el("h2",null,"检查实际记录"),el("p","small",forecast?"先商定时间间隔、什么时候开始比较和最后检查，以及预测时知道哪些过去观测。":"先核对数据格式、可用样本和划分。分类会检查重复输入，数值预测会按所选分组分开记录。这里不会拟合任何模型。"));
    if(!forecast){
      card.append(button("检查这份表格","primary",()=>act("private-audit",{...token,choices:{}})));return card
    }
    const c=a?.choices||{},form=el("form","plan-form");form.id="private-audit-form";
    function field(id,caption,type,value){const label=el("label","label",caption),input=el("input","plan-input");label.htmlFor=id;input.id=id;input.type=type;input.required=true;input.value=value??"";form.append(label,input);return input}
    function select(id,caption,options,value){const label=el("label","label",caption),box=el("select","plan-input");label.htmlFor=id;box.id=id;box.required=true;for(const [v,t] of options){const o=el("option",null,t);o.value=v;box.append(o)}box.value=value||"";form.append(label,box);return box}
    const timeBasis=select("private-time-basis","表里的时间是什么基准？",[["","请选择"],["local-label","当地记录的时间（不含时区）"],["utc","UTC 时间（带 Z）"]],c.time_basis);
    const step=field("private-step","每两次计划观测相隔多少分钟","number",c.step_minutes);step.min="1";step.max="10080";step.step="1";
    const validation=field("private-validation-start","从哪个时间开始比较方案","datetime-local",c.validation_start?.replace(/Z$/,""));
    const review=field("private-review-start","从哪个时间开始最后检查","datetime-local",c.review_start?.replace(/Z$/,""));
    const history=select("private-history","预测时知道什么？",[["","请选择"],["calendar","只知道日期和时间"],["lags","也能及时知道之前的真实观测"]],a?(c.lag_steps.length?"lags":"calendar"):"");
    const lags=field("private-lags","之前第几步（英文逗号分开）","text",c.lag_steps?.join(",")||"");lags.placeholder="例如 1,24,168";lags.disabled=history.value!=="lags";lags.required=!lags.disabled;history.addEventListener("change",()=>{lags.disabled=history.value!=="lags";lags.required=!lags.disabled});
    const actions=el("div","actions");if(editingAudit)actions.append(button("保留原检查","quiet",()=>{editingAudit=false;render()}));
    const submit=el("button","primary","检查这份时间表");submit.type="submit";actions.append(submit);form.append(actions);
    form.addEventListener("submit",e=>{e.preventDefault();const lag_steps=history.value==="calendar"?[]:lags.value.split(",").map(s=>Number(s.trim()));
      if(history.value==="lags"&&(!lags.value.trim()||lag_steps.some(n=>!Number.isSafeInteger(n)||n<1))){message("请填写正整数的历史步数，用逗号分开。");return}
      const suffix=timeBasis.value==="utc"?"Z":"";
      act("private-audit",{...token,choices:{time_basis:timeBasis.value,step_minutes:Number(step.value),validation_start:validation.value+suffix,review_start:review.value+suffix,lag_steps}})
    });card.append(form);return card
  }
  card.append(el("h2",null,plan?"自己的试验方案已经留存。":"实际记录检查完成。"),
              el("p","small","这些是按选定列和划分规则实际检查出的数量，不表示数据一定适合你的想法。没有训练。"));
  const counts=el("div","answers");
  const rows=[["原始记录",a.rows],["可用于学习",a.training_pool],["用于比较方案",a.validation],["留到最后检查",a.review]];
  if(a.classes!==undefined)rows.push(["答案类别",a.classes.toLocaleString("zh-CN")+" 类"]);
  if(a.duplicates_removed!==undefined)rows.push(["相同输入合并的重复记录",a.duplicates_removed]);
  if(a.missing_history!==undefined)rows.push(["缺少所需的早期观测",a.missing_history],["时间表未记录的时点",a.unrecorded_slots]);
  if(a.groups_per_partition)rows.push(["各批分组数",a.groups_per_partition.join(" / ")]);
  if(plan)rows.unshift(["这次实际学习的记录",plan.training]);
  for(const [name,value] of rows){const line=el("div","answer-row");line.append(el("span","small",name),el("b",null,typeof value==="number"?value.toLocaleString("zh-CN")+" 条":value));counts.append(line)}
  card.append(counts);
  if(forecast){
    card.append(el("p","small","时间边界："+a.choices.validation_start+" / "+a.choices.review_start+"；间隔 "+a.choices.step_minutes+" 分钟；"+(a.choices.lag_steps.length?"此前步数："+a.choices.lag_steps.join("、"):"仅使用时间信息")+"。"));
  }
  const warnings=a.warnings||{},hasWarnings=Object.keys(warnings).length>0;
  if(hasWarnings){
    const w=el("div","note");w.append(el("b",null,"有些输入值得再核对。"));
    if(warnings.constant_training_pool_columns)w.append(el("p","small",warnings.constant_training_pool_columns+" 列在训练池中的值不变。"));
    const inputNames=p.columns.filter(name=>["number","category"].includes(p.roles[name]));
    for(const [k,caption] of [["exact_answer_codes","与答案完全对应"],["repeated_answer_lookups","少量重复值指向特定答案"],["row_order_proxies","可能是文件行号"]]){
      if(warnings[k])w.append(el("p","small",caption+"："+warnings[k].positions.map(i=>inputNames[i-1]||("第 "+i+" 列")).join("、")+"。"))
    }
    w.append(el("p","small","这些是训练池的提示，并不能单独证明泄漏。请确认预测时实际有这些信息。"));card.append(w)
  }
  if(plan&&!editingPrivatePlan){
    card.append(el("p","note","已保存明确的训练预算和最后检查范围。还没有开始训练，也不会自动拟合。"));
    const r=el("div","actions");r.append(button(forecast?"修改试验方案":"修改学习数量","quiet",()=>{editingPrivatePlan=true;render()}));if(forecast)r.append(button("修改时间范围","quiet",()=>{editingAudit=true;render()}));r.append(button("确认自己的方案，开始本地训练","primary",()=>act("private-run",{private_revision:p.private_revision,audit_revision:t.audit_revision,plan_revision:t.plan_revision,plan_sha256:t.plan_sha256})));card.append(r);return card
  }
  const form=el("form","plan-form");form.id="private-plan-form";
  let budget,historyConsent,warnConsent;
  if(forecast){
    const l=el("label","plan-check");historyConsent=el("input");historyConsent.type="checkbox";historyConsent.required=true;historyConsent.id="private-history-consent";l.append(historyConsent,el("span",null,"同意只用第一个边界前所有符合条件的记录学习，不使用最后检查进行训练。"));form.append(l)
  }else{
    const label=el("label","label","这次用多少条已有答案学习？");budget=el("input","plan-input");budget.id="private-budget";label.htmlFor=budget.id;budget.type="number";budget.min=String(a.min_budget);budget.max=String(a.max_budget);budget.step="1";budget.required=true;budget.value=plan?.training??"";form.append(label,budget,el("p","small","可选范围 "+a.min_budget+" 到 "+a.max_budget+" 条；另外两批记录不会拿来学习。"))
    if(hasWarnings){const l=el("label","plan-check");warnConsent=el("input");warnConsent.type="checkbox";warnConsent.required=true;warnConsent.id="private-warning-consent";l.append(warnConsent,el("span",null,"我已核对上面的提示，确认这些输入在预测时确实可用。"));form.append(l)}
  }
  const row=el("div","actions");if(plan)row.append(button("保留原方案","quiet",()=>{editingPrivatePlan=false;render()}));
  if(forecast)row.append(button("修改时间范围","quiet",()=>{editingAudit=true;render()}));
  const submit=el("button","primary","留存这个试验方案（不训练）");submit.type="submit";row.append(submit);form.append(row);
  form.addEventListener("submit",e=>{e.preventDefault();const choices=forecast?{use_all_eligible_history:historyConsent.checked}:{budget:Number(budget.value)};
    if(warnConsent)choices.warnings_reviewed=warnConsent.checked;
    act("private-plan",{private_revision:p.private_revision,audit_revision:t.audit_revision,previous_plan:t.plan_revision||null,choices})
  });card.append(form);return card
}
function privateCard(){
  const p=state.private_source,card=el("section","card"),head=el("div","goal-meta");
  head.append(el("span","eyebrow","自己的资料 · 本机"),button("换一份资料","quiet",()=>{choosingSource=true;render()}));
  card.append(head,el("h2",null,"这张表格里有什么？"),el("p","small","已保存 "+p.columns.length+" 个列名，文件原始字节 "+p.bytes.toLocaleString("zh-CN")+(p.trial?.execution?"。当前试验已确认，进度见研究桌。":p.trial?.audit?"。当前记录已检查，没有开始训练。":"。还没核对每行，也没有开始训练。")));
  const detail=el("details","source-detail");detail.append(el("summary",null,"查看本地副本的指纹"),el("p","small fingerprint",p.csv_sha256));card.append(detail);
  if(p.roles&&!editingPrivate){
    card.append(el("h3",null,"列的用途已经留存。"));
    const rows=el("div","answers");for(const name of p.columns){const r=el("div","answer-row");r.append(el("span","small column-label",name),el("b",null,roleLabels[p.roles[name]]));rows.append(r)}card.append(rows,el("p","note",p.trial?"修改列用途会让旧的检查和试验方案不再适用。":"只是明确了你希望如何使用这些列。下一步要检查记录的数量、缺失和分组，当前不会训练。"));
    card.append(button("修改列用途","quiet",()=>{editingPrivate=true;render()}));return card
  }
  const form=el("form","plan-form");form.id="private-role-form";
  const forecast=p.kind==="rolling-forecast",textRoute=p.kind==="text-classification";
  const choices=textRoute?["answer","text","source","ignore"]:forecast?["answer","time","ignore"]:p.kind==="table-classification"?["answer","number","category","group","ignore"]:["answer","number","group","ignore"];
  card.append(el("p","small",textRoute?"指定文字和已有答案；如果文字来自不同收集批次，可指定来源。一列文字、一列答案，其余可以忽略。":forecast?"指定已有的真实观测值和观测时间，其余列暂不使用。":"告诉我每一列的用途。预测时拿不到的值应当忽略；如果同一对象被多次测量，用分组列标记同一对象。不要把答案当作输入。"));
  const selectors=[];
  p.columns.forEach((name,i)=>{
    const label=el("label","label column-label",name),select=el("select","plan-input");select.id="private-role-"+i;label.htmlFor=select.id;select.required=true;
    const none=el("option",null,"选择用途");none.value="";select.append(none);
    for(const v of choices){const o=el("option",null,roleLabels[v]);o.value=v;select.append(o)}
    select.value=p.roles?.[name]||"";selectors.push(select);form.append(label,select)
  });
  function check(id,caption){const label=el("label","plan-check"),input=el("input");input.type="checkbox";input.required=true;input.id=id;label.append(input,el("span",null,caption));form.append(label);return input}
  const inputCheck=check("private-input-review",forecast?"确认这是实际记录的时间与观测值，不把未来值当作当时知道的信息。":"确认所选输入在真正预测时能够获得，不包含答案或事后才知道的信息。");
  const groupCheck=check("private-group-review",textRoute?"已核对文字是否来自不同收集批次；不确定时可以先不保存。":forecast?"确认之后应按时间先后划分检查，而不是随机混合。":"已核对同一对象的重复测量；需要一起划分的记录已指定分组列。不确定时可以先不保存。");
  const row=el("div","actions");if(editingPrivate)row.append(button("保留原选择","quiet",()=>{editingPrivate=false;render()}));
  const submit=el("button","primary","保存列用途");submit.type="submit";row.append(submit);form.append(row);
  form.addEventListener("submit",e=>{e.preventDefault();const roles=Object.create(null);p.columns.forEach((name,i)=>roles[name]=selectors[i].value);
    const count=v=>Object.values(roles).filter(x=>x===v).length;
    if(count("answer")!==1||(textRoute?count("text")!==1||count("source")>1:forecast?count("time")!==1:count("number")+count("category")<1||count("group")>1||count("category")>4)){
      message(textRoute?"请选一列文字、一列答案，最多一个来源列。":forecast?"请选一个观测值及一个时间列。":"请选一个答案、至少一个输入、最多一个分组及四个类别输入。");return
    }
    act("private-roles",{private_revision:p.private_revision,roles,inputs_confirmed:inputCheck.checked,groups_confirmed:groupCheck.checked})
  });card.append(form);return card
}
async function prepareLocal(file,c){
  if(busy||!file){message("先选择这份资料的原档文件。");return}
  if(file.size!==c.source_bytes){message("这份文件的大小和已核对的原档不一样。请选原始文件。");return}
  lock(true);message("正在读取你选择的本地文件。");
  try{
    const encoded=await fileBase64(file);
    lock(false);
    await act("source-prepare",{source_revision:sourceToken(),mode:"file",content_base64:encoded})
  }catch(e){lock(false);message("没有读到完整的原档。请选择正确文件再试。")}
}
function preparationPane(c){
  const pane=el("div","prepare-pane");
  const prepared=state.prepared_data;
  if(prepared?.state==="prepared_and_verified"){
    pane.append(el("h3",null,"资料已经准备好了。"),el("p","note",prepared.rows.toLocaleString("zh-CN")+(state.trial_plan?.state==="run_complete"?" 条记录 · 原始资料指纹已核对，当前试验已完成。":" 条记录 · 原始资料指纹已核对。下一步商定试验方案，不会自动训练。")));
    const details=el("details","source-detail");details.append(el("summary",null,"查看资料指纹"),el("p","small fingerprint",prepared.csv_sha256));pane.append(details);return pane
  }
  if(prepared?.state==="prepared_needs_review"){
    pane.append(el("p","status","之前准备的文件需要重新核对；不会自动覆盖或训练。"));return pane
  }
  if(state.data_preparing){
    pane.append(el("p","note","正在准备资料。你可以稍后回来看看。"),button("重新查看进度","quiet",load));return pane
  }
  pane.append(el("h3",null,"准备这份资料"),el("p","small","选择一种方式。只使用刚刚核对的公开原档；不会把你的想法或本地文件发给资料网站。"));
  const label=el("label","label","已下载的原档"),input=el("input","file-input");input.type="file";input.id="source-file";label.htmlFor=input.id;
  pane.append(label,input,el("p","small","原档大小："+c.source_bytes.toLocaleString("zh-CN")+" 字节。先选文件，再明确准备。"));
  const row=el("div","actions");row.append(button("使用这个本地原档","primary",()=>prepareLocal(input.files?.[0],c)),button("下载并准备公开原档","choice",()=>act("source-prepare",{source_revision:sourceToken(),mode:"download"})));
  pane.append(row);return pane
}
async function downloadModel(plan,privateSource=false){
  const p=state?.private_source, t=p?.trial;
  if(busy||(privateSource?(t?.plan_sha256!==plan.sha256||t?.plan_revision!==plan.plan_revision):state?.trial_plan?.sha256!==plan.sha256))return;
  const selection=privateSource?{revision:state.revision,private_revision:p.private_revision,plan_revision:plan.plan_revision,plan_sha256:plan.sha256}
                               :{revision:state.revision,source_revision:sourceToken(),plan_sha256:plan.sha256};
  lock(true);message("正在核对并准备模型文件。不会重新训练。");
  try{
    const response=await fetch("/api/model-download",{method:"POST",headers:{"X-Desk-Token":token,"Content-Type":"application/json"},
      body:JSON.stringify(selection)});
    if(!response.ok){const body=await response.json();throw new Error(body.error||"没有准备好下载。")}
    if(response.headers.get("Content-Type")!=="application/zip")throw new Error("下载的文件格式不对。");
    const blob=await response.blob(),url=URL.createObjectURL(blob),link=el("a");
    link.href=url;link.download="trialplot-model.zip";document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
    message("已把模型文件交给浏览器下载。它仍然保存在本机，不会重新训练。")
  }catch(err){
    message((err.message||"没有完成下载")+" 原模型不会被覆盖。");
  }finally{lock(false)}
}
function textPredictor(plan){
  const pane=el("section","source-detail"),fields=el("div","choices"),out=el("div","note"),inputs=[];
  out.hidden=true;out.setAttribute("aria-live","polite");
  function clear(){out.hidden=true;out.replaceChildren()}
  function add(){
    const label=el("label","label","第 "+(inputs.length+1)+" 条新文字"),input=el("textarea");
    input.rows=3;input.maxLength=16384;input.placeholder="输入一条没有参与过试验的文字";input.addEventListener("input",clear);
    label.append(input);fields.append(label);inputs.push(input)
  }
  add();
  const more=button("再加一条文字","quiet",()=>{if(inputs.length<32)add();clear();more.hidden=inputs.length>=32;remove.hidden=false});
  const remove=button("移除最后一条","quiet",()=>{if(inputs.length>1){inputs.pop();fields.lastElementChild.remove();clear()}remove.hidden=inputs.length<=1;more.hidden=false});remove.hidden=true;
  const go=button("用这份模型判断新文字","primary",async()=>{
    if(busy)return;
    const texts=inputs.map(i=>i.value);
    if(texts.some(t=>!t.trim()||t.includes("\0"))||texts.reduce((n,t)=>n+new TextEncoder().encode(t).length,0)>32*1024){
      message("每条文字都不能为空，合计不超过 32 KiB。");return
    }
    const p=state?.private_source,t=p?.trial,r=t?.execution?.result;
    if(!r||t.plan_sha256!==plan.sha256||t.plan_revision!==plan.plan_revision||r.model_sha256!==plan.result.model_sha256){message("请先查看当前模型。");return}
    lock(true);inputs.forEach(i=>i.disabled=true);clear();message("");
    try{
      const body=await request("/api/private-text-predict",{revision:state.revision,private_revision:p.private_revision,plan_revision:plan.plan_revision,plan_sha256:plan.sha256,model_sha256:r.model_sha256,texts}),result=body.text_prediction;
      if(result.model_sha256!==r.model_sha256||result.retrained!==false||result.records!==texts.length)throw new Error("模型或返回数量不一致。");
      out.append(el("b",null,"模型给出了 "+result.records+" 个判断。"));
      for(const item of result.predictions){const row=el("div","answer-row");row.append(el("span","small","第 "+item.record+" 条文字"),el("b",null,item.answer));out.append(row)}
      out.append(el("p","small","这是模型的判断，还不知道对不对。没有重新训练。"));out.hidden=false
    }catch(e){message(e.message)}finally{lock(false);inputs.forEach(i=>i.disabled=false)}
  });
  const actions=el("div","actions");actions.append(more,remove,go);
  pane.append(el("h3",null,"拿别的文字试试看"),el("p","small","输入新的文字，不必填写答案。每次只判断你明确提交的文字，不重新训练，不发送到外部，也不会把输入保存进原表格。判断会显示你自己模型的类别名称。"),fields,actions,out);return pane
}
function tablePredictor(plan){
  const pane=el("section","source-detail"),privateSource=state.private_source;
  const columns=privateSource.columns.filter(c=>["number","category"].includes(privateSource.roles[c]));
  pane.append(el("h3",null,"拿新的记录试试看"));
  if(columns.length>64){pane.append(el("p","small","这份模型需要 "+columns.length+" 个输入。网页手填最多 64 个，请使用上面的模型 ZIP 和输入模板。"));return pane}
  pane.append(el("p","small","按模型原本的列和顺序填写。数值必须使用训练资料中的单位、量纲和测量方式；不会自动换算。无需填写答案、编号或分组信息。"));
  const fields=el("div","choices"),out=el("div","note"),inputs=[];out.hidden=true;out.setAttribute("aria-live","polite");
  function clear(){out.hidden=true;out.replaceChildren()}
  function add(){
    const index=inputs.length+1,group=el("section","card"),values=[];
    group.append(el("h4",null,"第 "+index+" 条新记录"));
    for(const col of columns){
      const category=privateSource.roles[col]==="category";
      const label=el("label","label","第 "+index+" 条 · "+col+"（"+(category?"类别":"数值")+"）"),input=el("input","file-input");
      input.type="text";input.maxLength=128;if(!category)input.inputMode="decimal";
      input.addEventListener("input",clear);label.append(input);group.append(label);values.push(input)
    }
    inputs.push(values);fields.append(group)
  }
  add();
  const more=button("再加一条记录","quiet",()=>{if(inputs.length<32)add();clear();more.hidden=inputs.length>=32;remove.hidden=false});
  const remove=button("移除最后一条","quiet",()=>{if(inputs.length>1){inputs.pop();fields.lastElementChild.remove();clear()}remove.hidden=inputs.length<=1;more.hidden=false});remove.hidden=true;
  const unitLabel=el("label","plan-check"),consent=el("input");consent.type="checkbox";unitLabel.append(consent,el("span",null,"我确认这些数值和类别的含义、单位与原资料一致。"));consent.addEventListener("change",clear);
  const go=button("用这份模型判断新记录","primary",async()=>{
    if(busy)return;
    const rows=inputs.map(r=>r.map(i=>i.value));
    if(!consent.checked){message("请先核对输入的含义和单位。");return}
    if(rows.some(r=>r.some(v=>!v.trim()||v.includes("\0")))||rows.flat().reduce((n,v)=>n+new TextEncoder().encode(v).length,0)>32*1024){message("每条记录都需要填全，合计不超过 32 KiB。");return}
    const p=state?.private_source,t=p?.trial,r=t?.execution?.result;
    if(!r||t.plan_sha256!==plan.sha256||t.plan_revision!==plan.plan_revision||r.model_sha256!==plan.result.model_sha256){message("请重新查看当前模型。");return}
    lock(true);inputs.flat().forEach(i=>i.disabled=true);consent.disabled=true;clear();message("");
    try{
      const body=await request("/api/private-table-predict",{revision:state.revision,private_revision:p.private_revision,plan_revision:plan.plan_revision,plan_sha256:plan.sha256,model_sha256:r.model_sha256,columns,rows,same_units:true}),result=body.table_prediction;
      if(result.model_sha256!==r.model_sha256||result.retrained!==false||result.records!==rows.length)throw new Error("模型或返回数量不一致。");
      out.append(el("b",null,"模型给出了 "+result.records+" 个判断。"));
      for(const item of result.predictions){const row=el("div","answer-row");row.append(el("span","small","第 "+item.record+" 条记录"),el("b",null,String(item.answer)));out.append(row)}
      if(result.category_check?.unseen?.length)out.append(el("p","small","有些类别值在模型学习时没有出现过；这些判断要更谨慎地使用。"));
      else if(result.category_check?.status==="vocabulary_unavailable")out.append(el("p","small","没有核实模型是否见过这些类别。"));
      out.append(el("p","small","这是模型的判断，不知道是否正确。没有保存新输入或重新训练。"));out.hidden=false
    }catch(e){message(e.message)}finally{lock(false);inputs.flat().forEach(i=>i.disabled=false);consent.disabled=false}
  });
  const actions=el("div","actions");actions.append(more,remove,go);pane.append(fields,unitLabel,actions,out);return pane
}
function forecastPredictor(plan){
  const pane=el("section","source-detail"),form=el("section","source-detail"),history=el("div","note"),out=el("div","note");
  form.hidden=true;history.hidden=true;out.hidden=true;out.setAttribute("aria-live","polite");
  const timeLabel=el("label","label","想预测的下一次观测时间"),time=el("input","file-input");time.type="text";time.maxLength=20;timeLabel.append(time);
  function selection(){
    const p=state?.private_source,t=p?.trial,r=t?.execution?.result;
    if(!r||t.plan_sha256!==plan.sha256||t.plan_revision!==plan.plan_revision||r.model_sha256!==plan.result.model_sha256)throw new Error("请重新查看当前模型。");
    return {revision:state.revision,private_revision:p.private_revision,plan_revision:plan.plan_revision,plan_sha256:plan.sha256,model_sha256:r.model_sha256}
  }
  const previewButton=button("核对这个时点需要的观测","primary",()=>prepare(time.value));
  form.append(timeLabel,previewButton);
  time.addEventListener("input",()=>{history.hidden=true;out.hidden=true;history.replaceChildren();out.replaceChildren()});
  async function prepare(at){
    if(busy)return;
    lock(true);time.disabled=true;history.hidden=true;out.hidden=true;message("");
    try{
      const base=selection(),body=await request("/api/private-forecast-preview",{...base,at}),p=body.forecast_preview;
      time.value=p.at;form.hidden=false;
      history.replaceChildren(el("h3",null,"这一步需要的真实观测"),el("p",null,"预测："+p.at+" · 间隔 "+p.step_minutes+" 分钟。"),
        el("p","small","原记录最后时间 "+p.last_audited_at+"；需要已经真实观测到 "+p.observed_through+"。"+(p.time_basis==="utc"?"UTC 时间须带 Z。":"使用原表的当地时间标签，不自动换算时区。")));
      const entries=[];
      for(const item of p.history){
        const label=el("label","label",item.time+(item.required_by_model?" · 模型所需历史观测":" · 确认这是最近一次真实观测"));
        if(item.available_in_audited_table){label.append(el("span","note","已在原记录中；使用原记录，不改动或显示数值。"));history.append(label)}
        else{const input=el("input","file-input");input.type="text";input.inputMode="decimal";input.maxLength=128;input.placeholder="只填真实观测值";label.append(input);history.append(label);entries.push([item.time,input]);input.addEventListener("input",()=>out.hidden=true)}
      }
      function consent(copy){const label=el("label","plan-check"),input=el("input");input.type="checkbox";label.append(input,el("span",null,copy));history.append(label);input.addEventListener("change",()=>out.hidden=true);return input}
      const observed=consent("我确认这些都是预测时已经获得的真实观测，不是猜测或模型预测值。");
      const units=consent("我确认观测的含义、单位和原资料一致。");
      const go=button("只预测下一次观测","primary",async()=>{
        if(busy)return;
        if(!observed.checked||!units.checked||entries.some(([,input])=>!input.value.trim())){message("请先填写齐全真实观测并核对单位。");return}
        lock(true);time.disabled=true;observed.disabled=true;units.disabled=true;entries.forEach(([,i])=>i.disabled=true);out.hidden=true;message("");
        try{
          const body=await request("/api/private-forecast-predict",{...selection(),at:p.at,preview_sha256:p.preview_sha256,
            observations:entries.map(([time,input])=>({time,value:input.value})),actual_observed:true,same_units:true}),r=body.forecast_prediction;
          if(r.model_sha256!==p.model_sha256||r.preview_sha256!==p.preview_sha256||r.retrained!==false)throw new Error("模型或预测时点不一致。");
          out.replaceChildren(el("b",null,"下一次观测的预测"),el("p",null,r.at),el("p","goal",String(r.prediction)),
            el("p","small","原答案字段："+p.target_column+"，单位与原表一致。这个估计没有置信区间，不代表未来一定准确。只预测这一步，没有把估计值当成后续真实观测，也没有重新训练。"));out.hidden=false
        }catch(e){message(e.message)}finally{lock(false);time.disabled=false;observed.disabled=false;units.disabled=false;entries.forEach(([,i])=>i.disabled=false)}
      });
      history.append(go);history.hidden=false
    }catch(e){message(e.message)}finally{lock(false);time.disabled=false}
  }
  pane.append(el("h3",null,"预测下一次真实观测"),el("p","small","这是一次向前的滚动预测，不是多步未来曲线。模型只使用原先确认的日期、时间和过去观测，不使用或猜测天气等未来外部信息。"),button("看看下一次预测需要什么","primary",()=>prepare(null)),form,history,out);return pane
}
function resultCard(card,plan,privateSource=false){
    const r=plan.result,m=r.metrics;
    card.append(el("h2",null,"第一次试验有了结果。"),el("p","small","预留到最后的 "+r.review_records.toLocaleString("zh-CN")+" 条记录上的结果，不代表未来一定准确。"));
    const counts=el("div","answers");
    const pct=n=>(n*100).toFixed(1)+"%";
    const num=n=>n.toLocaleString("zh-CN",{maximumFractionDigits:4});
    const classification=["table-classification","text-classification"].includes(plan.kind);
    const values=classification?[["正确判断比例",pct(m.accuracy)],["各类平均正确率",pct(m.balanced_accuracy)],["简单参照 · 各类平均正确率",pct(m.reference_balanced_accuracy)]]:
      [["平均偏差大小",num(m.mae)],["大偏差更敏感的误差",num(m.rmse)],["总猜典型值的平均偏差",num(m.reference_mae)]];
    for(const [lag,v] of Object.entries(m.past_observation_mae||{}))values.push([lag+" 步前观测作预测 · 平均偏差",num(v)]);
    for(const [label,value] of values){
      const row=el("div","answer-row");row.append(el("span","small",label),el("b",null,value));counts.append(row)
    }
    if(plan.kind==="text-classification")counts.append(el("p","small","正确 "+m.correct+" / "+r.review_records+" 条；总猜同一类别："+m.reference_correct+" / "+r.review_records+" 条。"));
    const beats=classification?m.balanced_accuracy>m.reference_balanced_accuracy:m.mae<Math.min(m.reference_mae,...Object.values(m.past_observation_mae||{}));
    card.append(counts);const ownerOutcome=successResult();if(ownerOutcome)card.append(ownerOutcome);
    card.append(el("p","note",beats?"这次比展示的所有简单参照好，但还需要用新资料检查。":"这次没有优于表现最好的简单参照。它仍是一个值得保留的试验结果，不会自动重训。"),
      el("h3",null,"模型已经保存在本机"),el("p","small","文件指纹和试验报告已核对。只加载你自己生成、信任的模型文件。"),
      el("p","small",r.model_file+" · "+r.model_bytes.toLocaleString("zh-CN")+" 字节"));
    const a=el("div","actions");a.append(button("下载我的模型（ZIP）","primary",()=>downloadModel(plan,privateSource)));card.append(a);
    card.append(el("p","small","包含模型、清单和使用说明，不含原始资料或试验报告。模型可能保留训练派生的信息，分享前请核对。"));
    const details=el("details","source-detail");details.append(el("summary",null,"查看本机位置和文件指纹"),el("p","small fingerprint",r.model_folder),el("p","small fingerprint",r.model_sha256));card.append(details);if(privateSource&&plan.kind==="text-classification")card.append(textPredictor(plan));
    if(privateSource&&["table-classification","numeric-prediction"].includes(plan.kind))card.append(tablePredictor(plan));
    if(privateSource&&plan.kind==="rolling-forecast")card.append(forecastPredictor(plan));return card
  }
function planCard(){
  const card=el("section","card"),plan=state.trial_plan,c=state.current_source.review.source_candidate;
  card.append(el("div","eyebrow",plan?.state==="run_complete"?"结果与复核 · 可以带走":plan?.state==="run_submitted"?"试验与训练 · 已确认":"试验与训练 · 先商量"));
  if(plan?.state==="plan_needs_review"){
    card.append(el("h2",null,"原方案需要重新核对。"),el("p","note","保留了原文件，不会自动覆盖或开始训练。"));return card
  }
  const forecast=c.kind==="rolling-forecast";
  if(plan?.state==="run_submitted"||plan?.state==="run_not_verified"){
    card.append(el("h2",null,plan.state==="run_submitted"?"训练方案已确认。":"这次结果尚未核实。"),
      el("p","note",plan.state==="run_submitted"?"本机已记录这次训练确认。你可以关掉这个页面，稍后回来查看。如果本机程序退出，试验可能中断，不会自动重跑。修改当前想法或资料后，这次结果不会再作为当前试验出现，已开始的计算可能继续。":"没有可核验的完整结果。保留原方案与记录，不会自动重跑。"),
      button("重新查看进度","quiet",load));return card
  }
  if(plan?.state==="run_complete")return resultCard(card,plan);
  if(plan&&!editingPlan){
    card.append(el("h2",null,"试验方案已经留在这里。"),el("p","small","这只是待核对的方案，还没有训练。你可以随时回来。"));
    const counts=el("div","answers");
    for(const [label,value] of [["用于训练",plan.training],["可供训练的记录",plan.training_pool],["用于选择方案",plan.validation],["留到最后检查",plan.review]]){
      const row=el("div","answer-row");row.append(el("span","small",label),el("b",null,value.toLocaleString("zh-CN")+" 条"));counts.append(row)
    }
    if(forecast){
      for(const [label,value] of [["选择方案从",plan.validation_start],["最后检查从",plan.review_start],["使用的早期观测",plan.lag_steps.length?plan.lag_steps.join("、")+" 步前":"只用时间信息"],["缺少早期观测",String(plan.missing_history)+" 条"]]){
        const row=el("div","answer-row");row.append(el("span","small",label),el("b",null,value));counts.append(row)
      }
    }
    card.append(counts,el("p","note",forecast?"最后检查期间，只能使用预测当时已知的旧观测，不拿最后检查的答案重新训练。记录数量不保证预测准确。":"最后检查的记录不会用于拟合或选择方案。记录数量并不保证适合你的想法，也不保证预测准确。"));
    const a=el("div","actions");a.append(button("修改试验方案","quiet",()=>{editingPlan=true;render();area.querySelector("#plan-form input")?.focus()}),button("确认方案，开始本地训练","primary",()=>act("trial-run",{source_revision:sourceToken(),plan_sha256:plan.sha256})));card.append(a);return card
  }
  card.append(el("h2",null,"我们怎样做第一次试验？"),el("p","small",forecast?"每次只预测下一次观测；先商定哪些旧记录当时可以拿到，以及怎样按时间检查。":"选出多少已有答案让模型学习。另留两批记录，一批比较不同方案，一批最后才检查。"));
  const form=el("form","plan-form");form.id="plan-form";
  function field(id,caption,type,value){
    const label=el("label","label",caption),input=el("input","plan-input");label.htmlFor=id;input.id=id;input.type=type;input.value=value??"";input.required=true;form.append(label,input);return input
  }
  let budget,validation,review,historyMode,lags,consent;
  if(forecast){
    validation=field("plan-validation","从何时开始比较方案（当地时间）","datetime-local",plan?.validation_start);
    review=field("plan-review","从何时开始最后检查（当地时间）","datetime-local",plan?.review_start);
    form.append(el("p","small","选择真实记录时间内的两个边界。训练只看第一个边界之前的记录。"));
    const label=el("label","label","预测时能及时知道什么？");label.htmlFor="plan-history";
    historyMode=el("select","plan-input");historyMode.id="plan-history";historyMode.required=true;
    for(const [v,t] of [["","请选择"],["calendar","只知道日期和时间"],["lags","也能知道之前的真实观测"]]){
      const o=el("option",null,t);o.value=v;historyMode.append(o)
    }
    historyMode.value=plan?(plan.lag_steps.length?"lags":"calendar"):"";form.append(label,historyMode);
    lags=field("plan-lags","之前第几步（每步一小时，英文逗号分开）","text",plan?.lag_steps.join(",")||"");
    lags.placeholder="例如 1,24,168";lags.required=historyMode.value==="lags";lags.disabled=historyMode.value!=="lags";
    historyMode.addEventListener("change",()=>{lags.required=historyMode.value==="lags";lags.disabled=historyMode.value!=="lags"});
    const check=el("label","plan-check");consent=el("input");consent.type="checkbox";consent.required=true;consent.checked=!!plan;
    check.append(consent,el("span",null,"同意使用第一个边界前所有符合条件的记录来学习。"));form.append(check);
  }else{
    budget=field("plan-budget","这次最多用多少条已有答案学习？","number",plan?.training);budget.min="1";budget.max=String(c.rows);budget.step="1";
    form.append(el("p","small","共有 "+c.rows.toLocaleString("zh-CN")+" 条原始记录；系统会先检查分组、可用数量与最后保留的记录，不会超出你的选择。"))
  }
  const actions=el("div","actions");
  if(plan)actions.append(button("保留原方案","quiet",()=>{editingPlan=false;render()}));
  const submit=el("button","primary","看看这份试验方案");submit.type="submit";actions.append(submit);form.append(actions);
  form.addEventListener("submit",e=>{
    e.preventDefault();
    if(forecast){
      const lagSteps=historyMode.value==="calendar"?[]:lags.value.split(",").map(s=>Number(s.trim()));
      if(historyMode.value==="lags"&&(!lags.value.trim()||lagSteps.some(n=>!Number.isSafeInteger(n)||n<1))){message("请填写正整数的历史步数，用逗号分开。");return}
      act("trial-plan",{source_revision:sourceToken(),previous_plan:plan?.sha256||null,validation_start:validation.value,review_start:review.value,lag_steps:lagSteps,use_all_eligible_history:consent.checked})
    }else act("trial-plan",{source_revision:sourceToken(),previous_plan:plan?.sha256||null,budget:Number(budget.value)})
  });
  card.append(form);return card
}
function sourceCard(){
  const card=el("section","card"),active=state.current_source;
  if(sourceLater){
    card.append(el("h2",null,"资料先留在这里。"),el("p","small","不用现在决定。已记录的选择保存在本机。"),button("继续看资料","primary",()=>{sourceLater=false;render()}));return card
  }
  if(!active||choosingSource)return sourceSelect();
  const r=active.review,c=r.source_candidate;
  const head=el("div","goal-meta");head.append(el("span","eyebrow","当前资料 · "+c.rows.toLocaleString("zh-CN")+" 条记录"),button("换一份资料","quiet",()=>{choosingSource=true;render()}));
  card.append(head,el("h2",null,sourceName(c)),el("p","source-target","已有答案 · "+targetName(c)),el("p","small",sourceNotes[c.source]||c.limitations));
  const details=el("details","source-detail"),summary=el("summary",null,"来源、许可与原始限制");details.append(summary,el("p","small",c.citation),el("p","small",c.doi+" · "+c.license),el("p","small",c.limitations));card.append(details);
  if(r.question){
    card.append(el("h3","source-question",r.question.question));
    const choices=el("div","choices");
    r.question.choices.forEach(x=>choices.append(button(x.label,"choice",()=>act("source-answer",{source_revision:sourceToken(),field:r.question.field,value:x.value}))));
    card.append(choices)
  }else if(r.state==="source_does_not_match"){
    card.append(el("h3",null,"这份资料不完全匹配。"),el("p","note","原来的想法不变。可以找别的资料，也可以先留在这里。"))
  }else if(r.state==="source_review_ready"){
    card.append(el("h3",null,"这份资料已经核对。"),preparationPane(c))
  }
  const answered=el("div","source-answers");
  for(const [k,v] of Object.entries(r.choices)){
    if(v!=="unknown"){const line=el("div","answer-row");line.append(el("span","small",sourceAxes[k]),el("b",null,v==="yes"?"已确认":"不匹配"));answered.append(line)}
  }
  if(r.state==="source_review_ready"){
    const detail=el("details","source-detail");detail.append(el("summary",null,"三项资料核对均已确认"),answered);card.append(detail)
  }else card.append(answered);
  const actions=el("div","actions");
  if(Object.values(r.choices).some(v=>v!=="unknown"))actions.append(button("重新核对","quiet",()=>act("source-reset",{source_revision:sourceToken()})));
  if(state.trial_plan?.state!=="run_complete")actions.append(button("先留在这里","quiet",()=>{sourceLater=true;render()}));card.append(actions);return card
}
function discussionCard(){
  const d=state?.discussion;
  if(!d||(!d.configured&&d.state==="not_requested")||!["discussion_open","idea_review_needed","research_open"].includes(state.state))return null;
  const note=el("aside","discussion-note");note.id="discussion-note";
  note.append(el("span","eyebrow","本地讨论 · 可选"));
  const turns=d.turns||[];
  if(d.suggestion)note.append(el("p","discussion-text",d.suggestion));
  else if(d.base_state==="unavailable"&&d.outcome!=="owner_started_dialogue"){
    note.append(el("p","small","这次没有留下可核对的建议。原想法不变。"));
  }
  for(const turn of turns){
    const pair=el("div","discussion-turn");
    pair.append(el("span","small","你的补充"),el("p","discussion-text owner-text",turn.user_text));
    if(turn.suggestion)pair.append(el("span","small","本地模型的思考"),el("p","discussion-text",turn.suggestion));
    else if(turn.state==="unavailable")pair.append(el("p","small","这次没有可核对的模型回复，你的补充仍留在这里。"));
    note.append(pair)
  }
  if(d.suggestion||turns.some(t=>t.suggestion))
    note.append(el("p","small","模型生成的文字可能不准确，只是讨论建议。它不会改动原话、代替你的选择或开始训练。"));
  if(d.state==="submitted"){
    note.append(el("p","small","这段讨论已留给本机模型。你可以继续自己的选择，不必在这里等。"),button("重新查看讨论","quiet",load));
    return note
  }
  if(d.state==="not_requested"&&d.configured){
    note.append(el("p","small","可以用自己的话补充，也可以请本机模型先说说它的思考。不会传出资料或开始训练。"),button("一起想想","choice",()=>act("discuss")));
  }
  if(d.configured&&turns.length<(d.max_turns||3)){
    const form=el("form","discussion-form");form.id="discussion-reply-form";
    const label=el("label","label","用自己的话补充（可选）");label.htmlFor="discussion-reply";
    const input=el("textarea","discussion-input");input.id="discussion-reply";input.required=true;input.maxLength=512;
    input.placeholder="比如：我更在意的是…… 或者，我还有一个问题。";
    const actions=el("div","actions"),submit=el("button","choice","把这句话留在讨论里");submit.type="submit";actions.append(submit);
    form.append(label,input,el("p","small","这段讨论只对应当前问题；选项仍由你决定，不用急着回答。"),actions);
    form.addEventListener("submit",e=>{e.preventDefault();if(input.value.trim())act("discuss-reply",{expected_turn:turns.length,text:input.value})});
    note.append(form)
  }else if(d.configured&&turns.length>=(d.max_turns||3)){
    note.append(el("p","small","这几轮想法已经留在当前问题下。你可以回看，继续选择，或修改原想法。"));
  }
  return note
}
function earlierOwnerNotes(){
  const h=state?.discussion?.owner_notes||[];
  if(!h.length)return null;
  const fold=el("details","source-detail earlier-owner-notes");
  fold.append(el("summary",null,"之前留下的补充 · "+h.length+" 条"));
  fold.append(el("p","small","这些是同一原始想法下的旧记录，只供你回看，不代表已经确认，也不会自动作为模型指令。"));
  for(const note of h){
    const group=el("div","discussion-turn");group.append(el("span","small",note.question),el("p","discussion-text",note.user_text));fold.append(group)
  }
  if(state.discussion.earlier_notes_exist)fold.append(el("p","small","较早记录仍保存在本机，这里显示最近12条。"));
  return fold
}
function render(){
  area.replaceChildren();area.setAttribute("aria-busy","false");imageStage=0;measurementStage=0;drawBoard();
  const idea=state.idea,st=state.state;
  document.querySelector("#desk-heading").textContent=idea?"慢慢把想法变成试验。":"今天，想研究些什么？";
  document.querySelector("#intro").textContent=idea?"你决定方向，我帮你把每个决定留在这里。":"从一个还不成形的想法开始，也很好。";
  if(!idea){area.append(editor(false),readinessCard());return}
  const original=el("div","card"),meta=el("div","goal-meta");meta.append(el("span","small","你的原始想法"),button("修改","quiet",()=>{area.replaceChildren(editor(true));area.querySelector("textarea").focus()}));original.append(meta,el("p","goal",idea.goal));const previousNotes=earlierOwnerNotes();if(previousNotes)original.append(previousNotes);const ownerSuccess=successSummary();if(ownerSuccess)original.append(ownerSuccess);area.append(original);
  if(st==="sample_review_needed"&&idea.route==="image-classification"){area.append(imageReview());return}
  if(st==="sample_review_needed"&&["numeric-measurements","numeric-measurement-resume"].includes(idea.route)){area.append(measurementCard());return}
  if(state.private_source){
    if(choosingSource)area.append(sourceSelect());
    else{
      if(state.private_source.roles&&!editingPrivate)area.append(privateAuditCard(state.private_source));
      const p=state.private_source;
      const textPlanReady=p.kind==="text-classification"&&p.trial?.plan?.native?.partitions&&!editingAudit&&!editingPrivatePlan;
      // Put the confirmed decision first. Keep the owner's original words and edit
      // control intact, directly below it, rather than making them scroll past it.
      if(textPlanReady&&!p.trial?.execution&&!editingPrivate)area.append(original);
      if((p.trial?.execution?.state==="run_complete"||textPlanReady)&&!editingPrivate){
        const fold=el("details","card source-fold");
        fold.append(el("summary",null,"查看自己的资料与列用途"),privateCard());area.append(fold)
      }else area.append(privateCard())
    }return
  }
  if((state.current_source||st==="sample_review_needed")&&((state.source_choices||[]).length||idea.route==="text-classification")){
    if(state.prepared_data?.state==="prepared_and_verified"&&!choosingSource&&!sourceLater)area.append(planCard());
    if(state.trial_plan?.state==="run_complete"&&!choosingSource&&!sourceLater){
      const fold=el("details","card source-fold");
      fold.append(el("summary",null,"查看资料、来源与适用范围 · "+state.prepared_data.rows.toLocaleString("zh-CN")+" 条记录"),sourceCard());
      area.append(fold)
    }else area.append(sourceCard());return
  }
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
    if(st==="sample_review_needed")card.append(el("p","note","本机环境已核对。下一步需要适合你想法的资料；这个方向暂时没有在本地公开来源目录中接入。"));
    else if(st==="environment_needs_attention")card.append(el("p","note",state.message),readinessCard());
    else {const criteria=successEditor();if(criteria)card.append(criteria);actions.append(button("确认想法","primary",()=>act("confirm")))}
    actions.append(button("先留在这里","quiet",()=>act("pause")));
  }
  const advisory=discussionCard();if(advisory)card.append(advisory);
  card.append(actions);area.append(card)
}
load();
setInterval(async()=>{
  const activeRun=s=>s?.private_source?.trial?.execution?.state||s?.trial_plan?.state;
  const runToken=s=>s?.private_source?.trial?.plan_revision||s?.trial_plan?.sha256;
  const discussing=state?.discussion?.state==="submitted"&&!!area.querySelector("#discussion-note");
  if(busy||document.hidden||choosingSource||sourceLater||editingPlan||editingPrivate||editingAudit||editingPrivatePlan||area.querySelector("#goal-input")||(!discussing&&activeRun(state)!=="run_submitted"))return;
  const old=state;
  try{
    const next=await request("/api/desk");
    if(state!==old||busy||choosingSource||sourceLater||editingPlan||editingPrivate||editingAudit||editingPrivatePlan||area.querySelector("#goal-input"))return;
    if(discussing&&next.revision===old.revision&&next.discussion?.state!=="submitted"){
      state=next;const fresh=discussionCard();const previous=area.querySelector("#discussion-note");
      if(previous&&fresh)previous.replaceWith(fresh);
    }else if(next.revision!==old.revision||runToken(next)!==runToken(old)
       ||(!discussing&&activeRun(next)!=="run_submitted")){state=next;render()}
  }catch(e){/* No retry of the operation; opening the board later reads its durable status. */}
},4000);

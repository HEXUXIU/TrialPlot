/* Real Chromium interaction with an installed local desk, no remote sites. */
const {chromium}=require("playwright");
const {spawn,execFileSync}=require("node:child_process");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const assert=require("node:assert/strict");

async function main(){
 const python=process.argv[2]||"python", screenshots=process.argv[3], sourceFile=process.argv[4],textStarterFile=process.argv[5];
 const root=fs.mkdtempSync(path.join(os.tmpdir(),"trialplot-web-"));
 const fixture=fs.mkdtempSync(path.join(os.tmpdir(),"trialplot-discussion-fixture-"));
 const fixtureBackend=path.join(fixture,"backend"),fixtureModel=path.join(fixture,"model.gguf");
 // Deliberately deterministic UI test double; genuine model execution is
 // independently tested by smoke_web_discussion.py with a real Qwen3 file.
 fs.writeFileSync(fixtureModel,"fictional test fixture, not model weights");
 // The local reply parser requires the final end marker after the text.
 fs.writeFileSync(fixtureBackend,"#!/bin/sh\nprintf '%s\\n' '这是固定的界面测试建议。<img src=\"https://invalid.example/never\"> [end of text]'\n",{mode:0o700});
 const server=spawn(python,["-I","-m","agentic_automl","desk","--state-file",path.join(root,"desk.sqlite"),
      "--discussion-backend",fixtureBackend,"--discussion-model",fixtureModel,"--trust-local-discussion"],{cwd:root,stdio:["ignore","pipe","pipe"]});
 let stderr="",browser;
 server.stderr.on("data",d=>stderr+=d);
 try{
   const origin=await new Promise((resolve,reject)=>{
     let s="";const timeout=setTimeout(()=>reject(Error("desk startup timeout: "+stderr)),15000);
     server.stdout.on("data",d=>{s+=d;const m=s.match(/http:\/\/127\.0\.0\.1:\d+/);if(m){clearTimeout(timeout);resolve(m[0])}});
     server.once("exit",c=>{clearTimeout(timeout);reject(Error("desk exited: "+c+" "+stderr))});
   });
   browser=await chromium.launch({headless:true,...(process.env.TRIALPLOT_TEST_CHROMIUM?{executablePath:process.env.TRIALPLOT_TEST_CHROMIUM}:{})});
   const context=await browser.newContext({viewport:{width:1280,height:900},locale:"zh-CN"});
   const errors=[],external=[];
   context.on("request",r=>{if(!r.url().startsWith(origin+"/"))external.push(r.url())});
   const page=await context.newPage();page.on("pageerror",e=>errors.push(e.message));
   const wait=async (heading)=>page.getByRole("heading",{name:heading,exact:true}).waitFor();
   await page.goto(origin);
   await page.getByLabel("用你自己的话写下想法").waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-empty.png"),animations:"disabled"});
   await page.keyboard.press("Tab");
   assert.equal(await page.evaluate(()=>document.activeElement.id),"goal-input");
   const readinessRequests=[];page.on("request",r=>{if(r.url().endsWith("/api/readiness"))readinessRequests.push(r.method())});
   assert.deepEqual(readinessRequests,[]);
   await page.getByText("先看看这台电脑是否准备好了（可选）",{exact:true}).click();
   assert.deepEqual(readinessRequests,[]);
   await page.getByRole("button",{name:"检查本机环境"}).click();
   await wait("基本环境已准备好。");
   assert.deepEqual(readinessRequests,["GET"]);
   for(const title of ["本机研究桌","表格分类","数值预测","文字分类","下一次观测预测","图片分类（可选）"]){
     const row=page.locator(".answer-row").filter({has:page.getByText(title,{exact:true})});
     assert.equal(await row.locator("b").textContent(),"检查通过");
   }
   await page.getByText("查看详细环境与配置提示",{exact:true}).click();
   await page.getByText("scikit-learn",{exact:true}).waitFor();
   assert(!fs.existsSync(path.join(root,"desk.sqlite")));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-readiness.png"),fullPage:true,animations:"disabled"});
   await page.getByText("先看看这台电脑是否准备好了（可选）",{exact:true}).click();
   const goal="我想知道测得的葡萄干形状能不能分辨品种。";
   await page.getByLabel("用你自己的话写下想法").fill(goal);
   await page.getByRole("button",{name:"把想法留在这里"}).click();
   await wait("你希望模型最后给出什么样的答案？");
   await page.getByRole("button",{name:"一起想想"}).click();
   await page.getByText('这是固定的界面测试建议。<img src="https://invalid.example/never">',{exact:true}).waitFor({timeout:30000});
   assert.equal(await page.locator("#discussion-note img").count(),0);
   await page.reload();await page.getByText('这是固定的界面测试建议。<img src="https://invalid.example/never">',{exact:true}).waitFor();
   await page.getByRole("heading",{name:"你希望模型最后给出什么样的答案？"}).waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-discussion-fixture.png"),animations:"disabled"});
   const replyOld=await context.newPage();await replyOld.goto(origin);
   await replyOld.getByLabel("用自己的话补充（可选）").fill("旧标签里的补充");
   const ownerNote='我更关心分错的情况。<img src="https://invalid.example/owner">';
   await page.getByLabel("用自己的话补充（可选）").fill(ownerNote);
   await page.getByRole("button",{name:"把这句话留在讨论里"}).click();
   await page.locator(".discussion-turn").getByText(ownerNote,{exact:true}).waitFor();
   await page.locator(".discussion-turn").getByText('这是固定的界面测试建议。<img src="https://invalid.example/never">',{exact:true}).waitFor({timeout:30000});
   assert.equal(await page.locator("#discussion-note img").count(),0);
   await replyOld.getByRole("button",{name:"把这句话留在讨论里"}).click();
   await replyOld.getByRole("button",{name:"重新查看研究桌"}).waitFor();
   await replyOld.close();
   await page.reload();await page.locator(".discussion-turn").getByText(ownerNote,{exact:true}).waitFor();
   assert.equal(await page.locator(".discussion-turn").count(),1);
   await page.getByRole("heading",{name:"你希望模型最后给出什么样的答案？"}).waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-discussion-reply-fixture.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   const dialogueMobile=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(dialogueMobile.client,dialogueMobile.scroll);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-discussion-reply-fixture.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:1280,height:900});
   await page.getByRole("button",{name:"判断属于哪一类"}).click();
   await wait("模型给出答案时，手里有什么信息？");
   await page.getByText("之前留下的补充 · 1 条",{exact:true}).click();
   await page.locator(".earlier-owner-notes").getByText(ownerNote,{exact:true}).waitFor();
   assert.equal(await page.locator(".earlier-owner-notes img").count(),0);
   assert.equal(await page.locator(".discussion-turn").count(),1);
   await page.getByText("之前留下的补充 · 1 条",{exact:true}).click();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-earlier-notes-closed.png"),fullPage:true,animations:"disabled"});

   await page.getByRole("button",{name:"表格里的测量值"}).click();
   await wait("我们先核对这个想法");
   assert.equal(await page.locator(".goal").textContent(),goal);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-review.png"),animations:"disabled"});
   await page.getByRole("button",{name:"先留在这里"}).click();
   await wait("想法在这儿等你。");
   await page.reload();
   await wait("想法在这儿等你。");
   await page.getByRole("button",{name:"继续讨论"}).click();
   await wait("我们先核对这个想法");
   const old=await context.newPage();
   await old.goto(origin);
   await old.getByRole("heading",{name:"我们先核对这个想法"}).waitFor();
   await page.getByRole("button",{name:"先留在这里"}).click();
   await wait("想法在这儿等你。");
   await old.getByRole("button",{name:"确认想法"}).click();
   await old.getByRole("button",{name:"重新查看研究桌"}).waitFor();
   await old.getByRole("button",{name:"重新查看研究桌"}).click();
   await old.getByRole("heading",{name:"想法在这儿等你。"}).waitFor();
   await old.close();
   await page.getByRole("button",{name:"继续讨论"}).click();
   await wait("我们先核对这个想法");
   const criteriaNote="我希望能区分真正有用的纸片。<img src=htt"+"ps://invalid.example/never>";
   const staleCriteria=await context.newPage();await staleCriteria.goto(origin);
   await staleCriteria.getByText("想先说说什么算有帮助？（可选）",{exact:true}).click();
   await staleCriteria.getByLabel("我希望它最后能帮我做到什么").fill("另一个标准");
   await page.setViewportSize({width:360,height:800});
   await page.getByText("想先说说什么算有帮助？（可选）",{exact:true}).click();
   await page.getByLabel("我希望它最后能帮我做到什么").fill(criteriaNote);
   await page.getByLabel("各类平均正确率至少多少 %（可留空）").fill("100");
   assert.equal(await page.evaluate(()=>document.documentElement.clientWidth===document.documentElement.scrollWidth),true);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-owner-success-condition.png"),fullPage:true,animations:"disabled"});
   await page.getByRole("button",{name:"把这个条件留在研究桌"}).click();
   await page.getByText("我希望这次试验做到什么",{exact:true}).waitFor();
   await staleCriteria.getByRole("button",{name:"把这个条件留在研究桌"}).click();
   await staleCriteria.getByText(/这次条件尚未保存/).waitFor();
   await staleCriteria.close();
   await page.reload();await wait("我们先核对这个想法");
   await page.getByText("我希望这次试验做到什么",{exact:true}).click();
   await page.getByText(criteriaNote,{exact:true}).waitFor();
   assert.equal(await page.locator(".owner-success-note img").count(),0);
   await page.setViewportSize({width:1280,height:900});
   await page.getByRole("button",{name:"确认想法"}).click();
   await wait("有没有合适的资料？");
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-source-picker.png"),animations:"disabled"});
   const collectionWrites=[];page.on("request",r=>{if(r.url().endsWith("/api/collection-template"))collectionWrites.push(r.postData())});
   await page.getByText("还没有合适的样本？先设计自己的记录表",{exact:true}).click();
   await page.setViewportSize({width:360,height:800});
   await page.getByLabel("第 1 列的名称").fill("长度");
   await page.getByLabel("第 2 列的名称").fill("宽度");
   await page.getByLabel("第 2 列的用途").selectOption("number");
   await page.getByRole("button",{name:"再加一列"}).click();
   await page.getByLabel("第 3 列的名称").fill("答案");
   await page.getByLabel("第 3 列的用途").selectOption("answer");
   await page.getByRole("button",{name:"再加一列"}).click();
   await page.getByLabel("第 4 列的名称").fill("来源");
   await page.getByLabel("第 4 列的用途").selectOption("group");
   await page.getByRole("button",{name:"下载我确认的空白记录表"}).click();
   assert.deepEqual(collectionWrites,[]);
   await page.getByText("这些列是我能实际记录的信息；真实答案由我自己的测量或核对获得。",{exact:true}).click();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-collection-template.png"),fullPage:true,animations:"disabled"});
   assert.equal(await page.evaluate(()=>document.documentElement.clientWidth===document.documentElement.scrollWidth),true);
   const collecting=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我确认的空白记录表"}).click();
   const collectionFile=await collecting;
   assert.equal(collectionFile.suggestedFilename(),"trialplot-collection.csv");
   const emptyCsv=fs.readFileSync(await collectionFile.path());
   assert.equal(emptyCsv.toString("utf8"),"\ufeff长度,宽度,答案,来源\r\n");
   assert.equal(collectionWrites.length,1);
   assert.equal(fs.existsSync(path.join(root,"desk.sqlite.trialplot")),false);
   await page.setViewportSize({width:1280,height:900});
   await page.getByLabel("选择自己的 CSV 文件").setInputFiles({name:"example.csv",mimeType:"text/csv",buffer:Buffer.concat([emptyCsv,Buffer.from(Array.from({length:100},(_,i)=>[i,i+1,"TEST_PRIVATE_ROW_"+(i%2),Math.floor(i/10)].join(",")).join("\n")+"\n")])});
   await page.getByRole("button",{name:"将这份表格留在本机"}).click();
   await wait("这张表格里有什么？");
   assert.equal(await page.getByRole("button",{name:"把这个条件留在研究桌"}).count(),0);
   assert(!((await page.locator("#workspace").textContent()).includes("TEST_PRIVATE_ROW")));
   const privateStale=await context.newPage();await privateStale.goto(origin);
   await privateStale.getByRole("heading",{name:"这张表格里有什么？"}).waitFor();
   const chooseRoles=async p=>{
     for(const [label,v] of [["长度","number"],["宽度","number"],["答案","answer"],["来源","group"]])await p.getByLabel(label,{exact:true}).selectOption(v);
     await p.locator("#private-input-review").check();await p.locator("#private-group-review").check();
     await p.getByRole("button",{name:"保存列用途"}).click();
   };
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-private-roles.png"),animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   const privateSize=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(privateSize.client,privateSize.scroll);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-roles.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:1280,height:900});
   await chooseRoles(page);
   await page.getByRole("heading",{name:"列的用途已经留存。"}).waitFor();
   await chooseRoles(privateStale);
   await privateStale.getByRole("button",{name:"重新查看研究桌"}).waitFor();
   await privateStale.close();
   await page.reload();await page.getByRole("heading",{name:"列的用途已经留存。"}).waitFor();
   await page.getByRole("button",{name:"检查这份表格"}).click();
   await page.getByRole("heading",{name:"实际记录检查完成。"}).waitFor();
   await page.getByText("60 条",{exact:true}).waitFor();
   await page.getByLabel("这次用多少条已有答案学习？").fill("20");
   await page.getByRole("button",{name:"留存这个试验方案（不训练）"}).click();
   await page.getByRole("heading",{name:"自己的试验方案已经留存。"}).waitFor();
   await page.reload();await page.getByRole("heading",{name:"自己的试验方案已经留存。"}).waitFor();
   assert(!((await page.locator("#workspace").textContent()).includes("TEST_PRIVATE_ROW")));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-private-plan.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   const plannedMobile=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(plannedMobile.client,plannedMobile.scroll);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-plan.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:1280,height:900});
   await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).click();
   await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor({timeout:60000});
   await page.reload();await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor();
   await page.getByRole("heading",{name:"回看你事先定的条件"}).waitFor();
   await page.getByText("这批最后检查记录还没有达到数字条件。",{exact:true}).waitFor();
   await page.getByText(/事先约定：各类平均正确率至少 100%/).waitFor();
   assert.equal(await page.locator(".owner-success-result img").count(),0);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-owner-success-result.png"),fullPage:true,animations:"disabled"});
   assert(!((await page.locator("#workspace").textContent()).includes("TEST_PRIVATE_ROW")));
   const privateDownload=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();
   const privateFile=await privateDownload;
   assert.equal(privateFile.suggestedFilename(),"trialplot-model.zip");
   const privateArchive=JSON.parse(execFileSync(python,["-I","-c",
     "import json,sys,zipfile,hashlib;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps({'names':sorted(z.namelist()),'sha':hashlib.sha256(z.read('model.joblib')).hexdigest(),'guide':z.read('README.md').decode(),'template':z.read('input-template.csv').decode()}))",await privateFile.path()],{encoding:"utf8"}));
   assert.deepEqual(privateArchive.names,["README.md","input-template.csv","model-manifest.json","model.joblib"]);
   assert(privateArchive.guide.includes("自己选择的本地表格"));
   assert(!privateArchive.guide.includes(criteriaNote));
   assert.equal(privateArchive.template,"长度,宽度\n");
   await page.getByText("查看本机位置和文件指纹").click();
   await page.getByText(privateArchive.sha,{exact:true}).waitFor();
   await page.getByText("查看本机位置和文件指纹").click();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-private-result.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   const fittedMobile=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(fittedMobile.client,fittedMobile.scroll);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-result.png"),fullPage:true,animations:"disabled"});
   const tablePredictions=[],tableFits=[];page.on("request",r=>{if(r.url().endsWith("/api/private-table-predict"))tablePredictions.push(r.postData());if(r.url().endsWith("/api/private-run"))tableFits.push(r.postData())});
   const length=page.getByLabel("第 1 条 · 长度（数值）"),width=page.getByLabel("第 1 条 · 宽度（数值）"),goTable=page.getByRole("button",{name:"用这份模型判断新记录"});
   await length.fill("0");await width.fill("1");await goTable.click();assert.deepEqual(tablePredictions,[]);
   await page.getByLabel("我确认这些数值和类别的含义、单位与原资料一致。").check();
   await goTable.click();await page.getByText(/未完成判断。请核对当前模型/).waitFor();
   await length.fill("101");await width.fill("102");
   await page.getByRole("button",{name:"再加一条记录"}).click();
   await page.getByLabel("第 2 条 · 长度（数值）").fill("105");await page.getByLabel("第 2 条 · 宽度（数值）").fill("106");
   assert.equal(tablePredictions.length,1);await goTable.click();
   await page.getByText("模型给出了 2 个判断。",{exact:true}).waitFor();
   const nativeTable=JSON.parse(execFileSync(python,["-I","-c",
      "import csv,sys,json,zipfile,tempfile;from pathlib import Path;import joblib;from agentic_automl.core import read_prediction_csv;from agentic_automl.decision import predict_bundle;t=tempfile.TemporaryDirectory();root=Path(t.name);z=zipfile.ZipFile(sys.argv[1]);z.extractall(root);p=root/'fresh.csv';f=p.open('w',newline='',encoding='utf-8');csv.writer(f).writerows([['长度','宽度'],['101','102'],['105','106']]);f.close();b=joblib.load(root/'model.joblib');print(json.dumps(predict_bundle(b,read_prediction_csv(p,b)).tolist()));t.cleanup()",await privateFile.path()],{encoding:"utf8"}));
   for(let i=0;i<2;i++){
     const row=page.locator(".answer-row").filter({has:page.getByText("第 "+(i+1)+" 条记录",{exact:true})});
     assert.equal(await row.locator("b").textContent(),nativeTable[i]);
   }
   assert.equal(tablePredictions.length,2);assert.deepEqual(tableFits,[]);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-table-predictions.png"),fullPage:true,animations:"disabled"});
   await page.reload();await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor();
   assert.equal(await page.getByLabel("第 1 条 · 长度（数值）").inputValue(),"");
   assert.equal(await page.getByText("模型给出了 2 个判断。",{exact:true}).count(),0);
   await page.setViewportSize({width:1280,height:900});
   await page.getByText("查看自己的资料与列用途",{exact:true}).click();
   await page.getByRole("button",{name:"换一份资料"}).click();
   await page.getByRole("button",{name:/葡萄干形状与品种/}).click();
   await wait("葡萄干形状与品种");
   await page.getByRole("heading",{name:"你打算交给模型的资料，和这份记录里的测量内容一样吗？"}).waitFor();
   await page.getByRole("button",{name:/^是/}).click();
   await page.getByRole("heading",{name:"这份资料已有的答案，就是你真正想预测的那件事吗？"}).waitFor();
   await page.getByRole("button",{name:/^不是/}).click();
   await page.getByRole("heading",{name:"这份资料不完全匹配。"}).waitFor();
   await page.reload();
   await page.getByRole("heading",{name:"这份资料不完全匹配。"}).waitFor();
   await page.getByRole("button",{name:"重新核对"}).click();
   for(const question of ["你打算交给模型的资料，和这份记录里的测量内容一样吗？",
     "这份资料已有的答案，就是你真正想预测的那件事吗？",
     "考虑这份资料的局限，它能支持你需要的验证吗？"]){
     await page.getByRole("heading",{name:question}).waitFor();
     await page.getByRole("button",{name:/^是/}).click();
   }
   await page.getByRole("heading",{name:"这份资料已经核对。"}).waitFor();
   await page.reload();
   await page.getByRole("heading",{name:"这份资料已经核对。"}).waitFor();
   assert.equal(await page.locator(".goal").textContent(),goal);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-source-ready.png"),animations:"disabled"});
   if(sourceFile){
     await page.getByLabel("已下载的原档").setInputFiles(sourceFile);
     await page.getByRole("button",{name:"使用这个本地原档"}).click();
     await page.getByRole("heading",{name:"资料已经准备好了。"}).waitFor();
     await page.reload();
     await page.getByRole("heading",{name:"资料已经准备好了。"}).waitFor();
     await page.getByText("900 条记录 · 原始资料指纹已核对。下一步商定试验方案，不会自动训练。").waitFor();
     if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-data-prepared.png"),animations:"disabled"});
     const stalePlan=await context.newPage();await stalePlan.goto(origin);
     await stalePlan.getByRole("heading",{name:"我们怎样做第一次试验？"}).waitFor();
     await page.getByLabel("这次最多用多少条已有答案学习？").fill("80");
     await page.getByRole("button",{name:"看看这份试验方案"}).click();
     await page.getByRole("heading",{name:"试验方案已经留在这里。"}).waitFor();
     await page.getByText("80 条",{exact:true}).waitFor();
     await stalePlan.getByLabel("这次最多用多少条已有答案学习？").fill("90");
     await stalePlan.getByRole("button",{name:"看看这份试验方案"}).click();
     await stalePlan.getByRole("button",{name:"重新查看研究桌"}).waitFor();
     await stalePlan.getByRole("button",{name:"重新查看研究桌"}).click();
     await stalePlan.getByText("80 条",{exact:true}).waitFor();
     await stalePlan.close();
     await page.reload();
     await page.getByText("80 条",{exact:true}).waitFor();
     await page.getByRole("button",{name:"修改试验方案"}).click();
     await page.getByLabel("这次最多用多少条已有答案学习？").fill("90");
     await page.getByRole("button",{name:"看看这份试验方案"}).click();
     await page.getByText("90 条",{exact:true}).waitFor();
     if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-plan-ready.png"),animations:"disabled"});
     const duplicate=await context.newPage();await duplicate.goto(origin);
     await duplicate.getByText("90 条",{exact:true}).waitFor();
     await page.getByRole("button",{name:"确认方案，开始本地训练"}).click();
     await duplicate.getByRole("button",{name:"确认方案，开始本地训练"}).click();
     await duplicate.getByRole("button",{name:"重新查看研究桌"}).waitFor();
     await duplicate.close();
     await page.reload();
     await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor({timeout:120000});
     await page.getByText("模型已经保存在本机",{exact:true}).waitFor();
     await page.reload();
     await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor();
     const downloaded=page.waitForEvent("download");
     await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();
     const saved=await downloaded;
     assert.equal(saved.suggestedFilename(),"trialplot-model.zip");
     const localPath=await saved.path();
     assert(localPath);
     const archive=JSON.parse(execFileSync(python,["-I","-c",
       "import json,sys,zipfile,hashlib;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps({'names':sorted(z.namelist()),'sha':hashlib.sha256(z.read('model.joblib')).hexdigest()}))",localPath],{encoding:"utf8"}));
     assert.deepEqual(archive.names,["README.md","input-template.csv","model-manifest.json","model.joblib"]);
     await page.getByText("查看本机位置和文件指纹").click();
     await page.getByText(archive.sha,{exact:true}).waitFor();
     await page.getByText("查看本机位置和文件指纹").click();
     if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-result.png"),animations:"disabled"});
   }
   await page.getByRole("button", {name:"修改",exact:true}).click();
   await page.getByLabel("用你自己的话写下想法").fill("我想把实验日志分成正常和异常。");
   await page.getByRole("button",{name:"保存新想法"}).click();
   await page.getByRole("button",{name:"判断属于哪一类"}).click();
   await page.getByRole("button",{name:/^一段文字/}).click();
   await page.getByRole("button",{name:"确认想法"}).click();
   await wait("有没有合适的资料？");
   if(textStarterFile){
     const starterWrites=[];page.on("request",r=>{if(r.url().endsWith("/api/starter-prepare"))starterWrites.push(r.postData())});
     await page.getByLabel("选择已下载的英文评论 ZIP 原档").setInputFiles(textStarterFile);
     assert.deepEqual(starterWrites,[]);
     await page.getByRole("button",{name:"只核对这份公开原档"}).click();assert.deepEqual(starterWrites,[]);
     await page.getByLabel("我知道这只是一个练习例子，不代表我的原始研究项目。").check();
     await page.getByRole("button",{name:"只核对这份公开原档"}).click();
     await page.getByText("已核对 3000 条英文评论，来自 3 个来源。",{exact:true}).waitFor();
     assert.equal(starterWrites.length,1);assert.equal(await page.getByRole("button",{name:"把这份示例表格留在本机"}).isVisible(),true);
     assert.equal(await page.getByRole("heading",{name:"这张表格里有什么？"}).count(),0);
     if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-reviewed-text-starter.png"),fullPage:true,animations:"disabled"});
   }
   await page.getByLabel("选择自己的 CSV 文件").setInputFiles({name:"logs.csv",mimeType:"text/csv",buffer:Buffer.from("文字,答案,来源\n"+["批次一","批次二"].flatMap(source=>["正常","异常"].flatMap(y=>Array.from({length:20},(_,i)=>["PRIVATE_TEXT_"+source+"_"+y+"_"+i,y,source].join(",")))).join("\n")+"\nPRIVATE_TEXT_CROSS,正常,批次一\nprivate_text_cross,正常,批次二\n")});
   await page.getByRole("button",{name:"将这份表格留在本机"}).click();
   await wait("这张表格里有什么？");
   for(const [i,value] of ["text","answer","source"].entries())await page.locator("#private-role-"+i).selectOption(value);
   await page.locator("#private-input-review").check();await page.locator("#private-group-review").check();
   await page.getByRole("button",{name:"保存列用途"}).click();
   await wait("这些文字，可以怎样比较？");
   await page.locator("#private-text-policy").selectOption("verbatim");
   await page.locator("#private-text-review-source").fill("批次二");
   await page.getByRole("button",{name:"检查我的文字样本"}).click();
   await wait("文字样本已经检查。");
   assert(!((await page.locator("#workspace").textContent()).includes("PRIVATE_TEXT")));
   assert.equal(await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).count(),0);
   await page.locator("#private-text-train").fill("8");
   await page.locator("#private-text-val").fill("4");
   await page.locator("#private-text-cross").check();
   await page.getByRole("button",{name:"留存这份文字试验方案"}).click();
   await page.getByRole("heading",{name:"这次文字试验方案已经留存。"}).waitFor();
   assert.equal(await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).count(),1);
   await page.reload();await page.getByRole("heading",{name:"这次文字试验方案已经留存。"}).waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-private-text-audit.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   await page.emulateMedia({reducedMotion:"reduce"});
   assert.equal(await page.locator(".card").first().evaluate(e=>getComputedStyle(e).animationName),"none");
   const dimensions=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(dimensions.client,dimensions.scroll);
   const split=page.locator("#text-split");
   assert.deepEqual(await split.locator("dt").allTextContents(),["用于学习","比较方案","最后检查"]);
   assert.deepEqual(await split.locator("dd").allTextContents(),["16 条","8 条","40 条"]);
   const details=page.locator("#text-check-details");
   assert.equal(await details.evaluate(e=>e.open),false);
   assert.equal(await page.locator("#workspace").locator(":scope > :first-child #text-split").count(),1);
   assert.equal(await page.getByText("你的原始想法",{exact:true}).count(),1);
   const layout=await page.evaluate(()=>{const section=document.querySelector("#text-split").parentElement;
     const y=e=>Math.round(e.getBoundingClientRect().top+window.scrollY);
     return {summary_top:y(section),confirm_bottom:y(section.querySelector("button.primary"))+Math.ceil(section.querySelector("button.primary").getBoundingClientRect().height),
       evidence_top:y(document.querySelector("#text-check-details")),page_height:document.documentElement.scrollHeight}});
   assert(layout.confirm_bottom<=800,"short fixture on 360×800: confirmation should fit on first screen; "+JSON.stringify(layout));
   assert(layout.confirm_bottom<=layout.evidence_top);
   const writes=[];const writeSpy=r=>{if(r.method()==="POST")writes.push(r.url())};page.on("request",writeSpy);
   const disclosure=details.locator("summary");await disclosure.focus();await page.keyboard.press("Enter");
   await details.getByText("原始记录",{exact:true}).waitFor();assert.equal(await details.locator(".answer-row").count(),14);
   await page.keyboard.press("Enter");assert.equal(await details.evaluate(e=>e.open),false);
   const rolesFold=page.getByText("查看自己的资料与列用途",{exact:true});
   await rolesFold.click();await page.getByRole("heading",{name:"列的用途已经留存。"}).waitFor();await rolesFold.click();
   assert.deepEqual(writes,[]);page.off("request",writeSpy);
   await page.evaluate(()=>window.scrollTo(0,0));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-text-decision-viewport.png"),animations:"disabled"});
   const buttons=await page.getByRole("button").evaluateAll(es=>es.map(e=>e.getBoundingClientRect().height));
   assert(buttons.every(h=>h>=44));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-confirmed.png"),fullPage:true,animations:"disabled"});
   await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).click();
   await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor({timeout:60000});
   await page.reload();await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor();
   assert(!((await page.locator("#workspace").textContent()).includes("PRIVATE_TEXT")));
   const downloadingText=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();
   const textFile=await downloadingText;
   const textArchive=JSON.parse(execFileSync(python,["-I","-c",
     "import json,sys,zipfile,hashlib;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps({'names':sorted(z.namelist()),'sha':hashlib.sha256(z.read('text-model.joblib')).hexdigest(),'template':z.read('input-template.csv').decode()}))",await textFile.path()],{encoding:"utf8"}));
   assert.deepEqual(textArchive.names,["README.md","input-template.csv","text-manifest.json","text-model.joblib"]);
   assert.equal(textArchive.template,"文字\n");
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-text-result.png"),fullPage:true,animations:"disabled"});
   const textInferences=[],textFits=[];page.on("request",r=>{if(r.url().endsWith("/api/private-text-predict"))textInferences.push(r.postData());if(r.url().endsWith("/api/private-run"))textFits.push(r.postData())});
   const firstText=page.getByLabel("第 1 条新文字"),goText=page.getByRole("button",{name:"用这份模型判断新文字"});
   await firstText.fill("  private_text_cross  ");
   assert.deepEqual(textInferences,[]);await goText.click();
   await page.getByText(/未完成判断。请核对仍是同一份本地模型/).waitFor();
   const trialTexts=["新的检测日志\n记录正常。","另一个新的日志，发现异常。"];
   await firstText.fill(trialTexts[0]);await page.getByRole("button",{name:"再加一条文字"}).click();await page.getByLabel("第 2 条新文字").fill(trialTexts[1]);
   assert.equal(textInferences.length,1);await goText.click();
   await page.getByText("模型给出了 2 个判断。",{exact:true}).waitFor();
   const textPredictions=JSON.parse(execFileSync(python,["-I","-c",
      "import csv,json,sys,tempfile,zipfile;from pathlib import Path;from agentic_automl.text_run import predict_text;td=tempfile.TemporaryDirectory();root=Path(td.name);z=zipfile.ZipFile(sys.argv[1]);z.extractall(root);src=root/'fresh.csv';f=src.open('w',newline='',encoding='utf-8');w=csv.writer(f);w.writerows([['文字'],*[ [t] for t in json.loads(sys.argv[2]) ]]);f.close();print(json.dumps(predict_text(root,src)['predictions'],ensure_ascii=False));td.cleanup()",await textFile.path(),JSON.stringify(trialTexts)],{encoding:"utf8"}));
   for(let i=0;i<2;i++){
     const row=page.locator(".answer-row").filter({has:page.getByText("第 "+(i+1)+" 条文字",{exact:true})});
     assert.equal(await row.locator("b").textContent(),textPredictions[i]);
   }
   assert.equal(textInferences.length,2);assert.deepEqual(textFits,[]);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-text-predictions.png"),fullPage:true,animations:"disabled"});
   await page.reload();await page.getByRole("heading",{name:"第一次试验有了结果。"}).waitFor();
   assert.equal(await page.getByLabel("第 1 条新文字").inputValue(),"");
   assert.equal(await page.getByText("模型给出了 2 个判断。",{exact:true}).count(),0);
   await page.getByRole("button",{name:"修改",exact:true}).click();
   await page.getByLabel("用你自己的话写下想法").fill("我想把手写数字照片分成两类。");
   await page.getByRole("button",{name:"保存新想法"}).click();
   await page.getByRole("button",{name:"判断属于哪一类"}).click();
   await page.getByRole("button",{name:/^一张图片/}).click();
   await page.getByRole("button",{name:"确认想法"}).click();
   await wait("先看看图片和已有答案");
   const starterImageWrites=[],starterAuditWrites=[];page.on("request",r=>{if(r.url().endsWith("/api/starter-prepare"))starterImageWrites.push(r.postData());if(r.url().endsWith("/api/private-image-check"))starterAuditWrites.push(r.postData())});
   await page.getByRole("button",{name:"核对本机手写数字示例"}).click();assert.deepEqual(starterImageWrites,[]);
   await page.getByLabel("我知道这只是一个练习例子，不代表我的原始研究项目。").check();
   await page.getByRole("button",{name:"核对本机手写数字示例"}).click();
   await page.getByText("已核验 40 张 8×8 灰度图片。",{exact:true}).waitFor();
   assert.equal(starterImageWrites.length,1);assert.deepEqual(starterAuditWrites,[]);
   await page.getByRole("button",{name:"把示例放进两组图片"}).click();
   assert.equal(await page.getByLabel("第 1 类图片").evaluate(i=>i.files.length),20);
   assert.equal(await page.getByLabel("第 2 类图片").evaluate(i=>i.files.length),20);
   assert.deepEqual(starterAuditWrites,[]);
   await page.getByRole("button",{name:"只核对这些图片"}).click();await page.getByText("读到了 40 张，分属 2 类。",{exact:true}).waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-reviewed-image-starter.png"),fullPage:true,animations:"disabled"});
   const imgData=execFileSync(python,["-I","-c","import io,sys;from PIL import Image;f=io.BytesIO();Image.new('L',(3,4),33).save(f,'PNG');sys.stdout.buffer.write(f.getvalue())"]);
   const imageWrites=[];page.on("request",r=>{if(r.url().endsWith("/api/private-image-check"))imageWrites.push(r.postData())});
   for (let i=1;i<=2;i++)await page.getByLabel("第 "+i+" 类图片").setInputFiles({name:"PRIVATE_SAMPLE.png",mimeType:"image/png",buffer:imgData});
   assert.deepEqual(imageWrites,[]);await page.getByRole("button",{name:"只核对这些图片"}).click();
   await page.getByText("读到了 2 张，分属 2 类。",{exact:true}).waitFor();
   await page.getByText(/其中 1 组被放进了不同类别/).waitFor();
   assert.equal(imageWrites.length,1);assert(!imageWrites[0].includes("PRIVATE_SAMPLE"));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-image-audit.png"),fullPage:true,animations:"disabled"});
   const photoGroups=JSON.parse(execFileSync(python,["-I","-c",
     `import base64,io,json
from PIL import Image
from sklearn.datasets import load_digits
d=load_digits()
g=[]
first=None
for label in (0,1):
    part=[]
    for i in (d.target==label).nonzero()[0][:20]:
        im=Image.fromarray((d.images[i]*(255/16)).round().astype("uint8"))
        if first is None:first=im
        f=io.BytesIO()
        im.save(f,format="PNG")
        part.append(base64.b64encode(f.getvalue()).decode())
    g.append(part)
f=io.BytesIO()
first.save(f,format="PNG",compress_level=0)
g[1].append(base64.b64encode(f.getvalue()).decode())
print(json.dumps(g))`],{encoding:"utf8"}));
   for (let i=0;i<2;i++)await page.getByLabel("第 "+(i+1)+" 类图片").setInputFiles(photoGroups[i].map((v,k)=>({name:"PRIVATE_"+k+".png",mimeType:"image/png",buffer:Buffer.from(v,"base64")})));
   assert.equal(imageWrites.length,1);
   assert.equal(await page.getByRole("button",{name:"只拟定试验方案"}).isVisible(),false);
   await page.getByLabel("第 1 类名称（可选）").fill("数字零");
   await page.getByRole("button",{name:"只核对这些图片"}).click();
   await page.getByText("请给每一类取不同的名称，或全部留空。",{exact:true}).waitFor();
   assert.equal(imageWrites.length,1);
   await page.getByLabel("第 2 类名称（可选）").fill("数字一");
   await page.getByRole("button",{name:"只核对这些图片"}).click();
   await page.getByText("读到了 41 张，分属 2 类。",{exact:true}).waitFor();
   await page.getByText("第 1 类 · 数字零；第 2 类 · 数字一",{exact:true}).waitFor();
   assert.equal(await page.evaluate(()=>document.documentElement.clientWidth===document.documentElement.scrollWidth),true);
   await page.getByLabel("第 1 类名称（可选）").fill("新名称");
   assert.equal(await page.getByRole("button",{name:"只拟定试验方案"}).isVisible(),false);
   await page.getByLabel("第 1 类名称（可选）").fill("数字零");
   assert.equal(await page.getByRole("button",{name:"只拟定试验方案"}).isVisible(),false);
   await page.getByRole("button",{name:"只核对这些图片"}).click();
   await page.getByText("第 1 类 · 数字零；第 2 类 · 数字一",{exact:true}).waitFor();
   const planWrites=[],imageRuns=[];page.on("request",r=>{if(r.url().endsWith("/api/private-image-plan"))planWrites.push(r.postData());if(r.url().endsWith("/api/private-image-run"))imageRuns.push(r.postData())});
   await page.getByLabel("模型看什么？").selectOption("original-gray");
   await page.getByLabel("图片尺寸怎么处理？").selectOption("original");
   assert.deepEqual(planWrites,[]);
   await page.getByRole("button",{name:"只拟定试验方案"}).click();
   await page.getByText(/未生成方案。请核对/).waitFor();
   await page.getByLabel("类别互相矛盾的重复图片，整组都不参与试验；不删除原文件").check();
   await page.getByRole("button",{name:"只拟定试验方案"}).click();
   await page.getByText("第 1 类 · 数字零：训练池 15 张 · 选模型 2 张 · 最后复核 2 张",{exact:true}).waitFor();
   await page.getByText("第 2 类 · 数字一：训练池 16 张 · 选模型 2 张 · 最后复核 2 张",{exact:true}).waitFor();
   assert.equal(planWrites.length,2);assert(!planWrites[1].includes("PRIVATE_"));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-image-plan.png"),fullPage:true,animations:"disabled"});
   assert.deepEqual(imageRuns,[]);
   await page.getByLabel("每类实际用多少张来训练？").fill("15");
   await page.getByRole("button",{name:"确认这个方案，开始本地训练"}).click();
   await wait("图片试验有了结果。");
   await page.getByText(/用了 30 张训练图片，最后复核答对/).waitFor();
   assert.equal(await page.locator("#mobile-stage").textContent(),"04 · 实测结果与临时模型");
   assert.equal(imageRuns.length,1);assert(!imageRuns[0].includes("PRIVATE_"));
   const gettingImage=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我的图片模型（ZIP）"}).click();
   const imageDownload=await gettingImage;
   const imageArchive=JSON.parse(execFileSync(python,["-I","-c",
      "import json,sys,zipfile,hashlib;z=zipfile.ZipFile(sys.argv[1]);m=json.loads(z.read('image-manifest.json'));assert z.testzip() is None;assert hashlib.sha256(z.read('image-model.joblib')).hexdigest()==m['model_sha256'];print(json.dumps({'names':sorted(z.namelist()) ,'template':z.read('input-template.csv').decode(),'labels':json.loads(z.read('class-labels.json')),'model_sha256':m['model_sha256']}))",await imageDownload.path()],{encoding:"utf8"}));
   assert.deepEqual(imageArchive.names,["README.md","class-labels.json","image-manifest.json","image-model.joblib","input-template.csv"]);
   assert.deepEqual(imageArchive.labels,{class_names:["数字零","数字一"],model_sha256:imageArchive.model_sha256});
   assert.equal(imageArchive.template,"image\n");assert.equal(imageRuns.length,1);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-image-result.png"),fullPage:true,animations:"disabled"});
   const inference=[];page.on("request",r=>{if(r.url().endsWith("/api/private-image-predict"))inference.push(r.postData())});
   const chooser=page.getByLabel("选择没参与过试验的图片（无需答案）"),judge=page.getByRole("button",{name:"用这份模型判断新图片"});
   await chooser.setInputFiles({name:"PRIVATE_REPEATED.png",mimeType:"image/png",buffer:Buffer.from(photoGroups[0][0],"base64")});
   assert.deepEqual(inference,[]);await judge.click();
   await page.getByText(/未完成判断。请核对仍是当前模型/).waitFor();
   const freshPhotos=JSON.parse(execFileSync(python,["-I","-c",
     `import base64,io,json
from PIL import Image
from sklearn.datasets import load_digits
d=load_digits()
photos=[]
for label in (0,1):
    for i in (d.target==label).nonzero()[0][20:30]:
        im=Image.fromarray((d.images[i]*(255/16)).round().astype("uint8"))
        f=io.BytesIO()
        im.save(f,format="PNG")
        photos.append(base64.b64encode(f.getvalue()).decode())
print(json.dumps(photos))`],{encoding:"utf8"}));
   await chooser.setInputFiles(freshPhotos.map((x,i)=>({name:"PRIVATE_NEW_"+i+".png",mimeType:"image/png",buffer:Buffer.from(x,"base64")})));
   assert.equal(inference.length,1);await judge.click();
   await page.getByText("模型给出了 20 个判断。",{exact:true}).waitFor();
   const firstPrediction=page.locator(".answer-row").filter({has:page.getByText("第 1 张图片",{exact:true})});
   const lastPrediction=page.locator(".answer-row").filter({has:page.getByText("第 20 张图片",{exact:true})});
   assert.equal(await firstPrediction.locator("b").textContent(),"第 1 类 · 数字零");
   assert.equal(await lastPrediction.locator("b").textContent(),"第 2 类 · 数字一");
   assert.equal(inference.length,2);assert(!inference[1].includes("PRIVATE_NEW"));assert.equal(imageRuns.length,1);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-image-predictions.png"),fullPage:true,animations:"disabled"});
   await page.reload();await wait("我们先核对这个想法");
   assert.equal(await page.getByText("读到了 2 张，分属 2 类。",{exact:true}).count(),0);
   await page.getByRole("button",{name:"修改",exact:true}).click();
   await page.getByLabel("用你自己的话写下想法").fill("我想用温度估计一个数值。");
   await page.getByRole("button",{name:"保存新想法"}).click();
   await page.getByRole("button",{name:"给出一个数值"}).click();
   await page.getByRole("button",{name:"表格里的测量值"}).click();
   await page.getByRole("button",{name:"这张表已有完整的数值答案"}).click();
   await page.getByRole("button",{name:"确认想法"}).click();
   await page.getByLabel("选择自己的 CSV 文件").setInputFiles({name:"numeric.csv",mimeType:"text/csv",buffer:Buffer.from("温度,结果\n"+Array.from({length:100},(_,i)=>[i,2*i+1].join(",")).join("\n")+"\n")});
   await page.getByRole("button",{name:"将这份表格留在本机"}).click();
   await page.getByLabel("温度",{exact:true}).selectOption("number");await page.getByLabel("结果",{exact:true}).selectOption("answer");
   await page.locator("#private-input-review").check();await page.locator("#private-group-review").check();
   await page.getByRole("button",{name:"保存列用途"}).click();
   await page.getByRole("button",{name:"检查这份表格"}).click();
   await page.getByLabel("这次用多少条已有答案学习？").fill("20");
   if(await page.locator("#private-warning-consent").count())await page.locator("#private-warning-consent").check();
   await page.getByRole("button",{name:"留存这个试验方案（不训练）"}).click();
   await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).click();
   await wait("第一次试验有了结果。");
   const gettingNumeric=page.waitForEvent("download");await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();
   const numericFile=await gettingNumeric;
   const predictionCount=tablePredictions.length,fitCount=tableFits.length;
   await page.getByLabel("第 1 条 · 温度（数值）").fill("101");
   await page.getByLabel("我确认这些数值和类别的含义、单位与原资料一致。").check();
   await page.getByRole("button",{name:"用这份模型判断新记录"}).click();
   await page.getByText("模型给出了 1 个判断。",{exact:true}).waitFor();
   const numericNative=JSON.parse(execFileSync(python,["-I","-c",
      "import csv,sys,json,zipfile,tempfile;from pathlib import Path;from agentic_automl.numeric_run import predict_numeric;t=tempfile.TemporaryDirectory();root=Path(t.name);z=zipfile.ZipFile(sys.argv[1]);z.extractall(root);p=root/'fresh.csv';p.write_text('温度\\n101\\n',encoding='utf-8');print(json.dumps(predict_numeric(root,p)['predictions']));t.cleanup()",await numericFile.path()],{encoding:"utf8"}));
   const numericRow=page.locator(".answer-row").filter({has:page.getByText("第 1 条记录",{exact:true})});
   assert.equal(Number(await numericRow.locator("b").textContent()),numericNative[0]);
   assert.equal(tablePredictions.length,predictionCount+1);assert.equal(tableFits.length,fitCount);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-numeric-predictions.png"),fullPage:true,animations:"disabled"});
   await page.getByRole("button",{name:"修改",exact:true}).click();
   await page.getByLabel("用你自己的话写下想法").fill("我想估计下一小时观察量。");
   await page.getByRole("button",{name:"保存新想法"}).click();
   await page.getByRole("button",{name:"预测未来观测"}).click();
   await page.getByRole("button",{name:"按时间记录的历史观测"}).click();
   await page.getByRole("button",{name:/^下一次观测/}).click();
   await page.getByRole("button",{name:/^会/}).click();
   await page.getByRole("button",{name:"确认想法"}).click();
   const stamp=i=>new Date(Date.UTC(2024,0,1,i)).toISOString().slice(0,16);
   const count=i=>10+2*(i%24)+Math.floor(i/24);
   await page.getByLabel("选择自己的 CSV 文件").setInputFiles({name:"forecast.csv",mimeType:"text/csv",buffer:Buffer.from("时间,观测量\n"+Array.from({length:120},(_,i)=>[stamp(i),count(i)].join(",")).join("\n")+"\n")});
   await page.getByRole("button",{name:"将这份表格留在本机"}).click();
   await page.getByLabel("时间",{exact:true}).selectOption("time");await page.getByLabel("观测量",{exact:true}).selectOption("answer");
   await page.locator("#private-input-review").check();await page.locator("#private-group-review").check();await page.getByRole("button",{name:"保存列用途"}).click();
   await page.locator("#private-time-basis").selectOption("local-label");await page.locator("#private-step").fill("60");
   await page.locator("#private-validation-start").fill(stamp(48));await page.locator("#private-review-start").fill(stamp(72));
   await page.locator("#private-history").selectOption("lags");await page.locator("#private-lags").fill("1,24");await page.getByRole("button",{name:"检查这份时间表"}).click();
   await page.locator("#private-history-consent").check();await page.getByRole("button",{name:"留存这个试验方案（不训练）"}).click();
   await page.getByRole("button",{name:"确认自己的方案，开始本地训练"}).click();await wait("第一次试验有了结果。");
   const gettingForecast=page.waitForEvent("download");await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();const forecastFile=await gettingForecast;
   const forecastRequests=[];page.on("request",r=>{if(r.url().endsWith("/api/private-forecast-predict"))forecastRequests.push(r.postData())});
   const oldFitCount=tableFits.length;
   const prepareForecast=page.getByRole("button",{name:"看看下一次预测需要什么"});
   const at=page.getByLabel("想预测的下一次观测时间"),singleForecast=page.getByRole("button",{name:"只预测下一次观测"});
   assert.equal(await at.isVisible(),false);
   // Hold an actual response after the installed desk has produced it.
   // This is not mocked forecast data and cannot accidentally pass on a
   // too-fast local machine: verify the field remains hidden until delivery.
   let releasePreview,previewArrived,previewFailed;
   const previewGate=new Promise(resolve=>{releasePreview=resolve});
   const previewReady=new Promise((resolve,reject)=>{previewArrived=resolve;previewFailed=reject});
   const delayRealPreview=async route=>{
     try{
       const genuine=await route.fetch();previewArrived();
       await previewGate;await route.fulfill({response:genuine});
     }catch(error){previewFailed(error);await route.abort().catch(()=>{})}
   };
   await page.route("**/api/private-forecast-preview",delayRealPreview);
   try{
     await prepareForecast.click();await previewReady;
     assert.equal(await at.isVisible(),false);assert.equal(await singleForecast.isVisible(),false);
     assert.deepEqual(forecastRequests,[]);
   }finally{releasePreview()}
   await page.getByRole("heading",{name:"这一步需要的真实观测"}).waitFor();
   await page.unroute("**/api/private-forecast-preview",delayRealPreview);
   assert.equal(await at.inputValue(),stamp(120));
   await prepareForecast.focus();await page.keyboard.press("Tab");
   assert.equal(await at.evaluate(element=>document.activeElement===element),true);
   await singleForecast.click();assert.deepEqual(forecastRequests,[]);
   const confirmActual=()=>page.getByLabel("我确认这些都是预测时已经获得的真实观测，不是猜测或模型预测值。").check();
   const confirmUnits=()=>page.getByLabel("我确认观测的含义、单位和原资料一致。").check();
   await confirmActual();await confirmUnits();await singleForecast.click();
   await page.getByText("下一次观测的预测",{exact:true}).waitFor();
   async function forecastNative(target,lags){
     return JSON.parse(execFileSync(python,["-I","-c",
       "import csv,sys,json,zipfile,tempfile;from pathlib import Path;from agentic_automl.forecast_run import predict_forecast;t=tempfile.TemporaryDirectory();root=Path(t.name);z=zipfile.ZipFile(sys.argv[1]);z.extractall(root);p=root/'actual.csv';f=p.open('w',newline='',encoding='utf-8');csv.writer(f).writerows([['时间','观测量'],*json.loads(sys.argv[3])]);f.close();print(json.dumps(predict_forecast(root,sys.argv[2],p)['prediction']));t.cleanup()",await forecastFile.path(),target,JSON.stringify(lags)],{encoding:"utf8"}))
   }
   const valueForecast=()=>page.getByText("下一次观测的预测",{exact:true}).locator("..").locator("p.goal").textContent();
   assert.equal(Number(await valueForecast()),await forecastNative(stamp(120),[[stamp(96),count(96)],[stamp(119),count(119)]]));
   await at.fill("2024-01-06T00:30");
   assert.equal(await singleForecast.isVisible(),false);assert.equal(await page.getByText("下一次观测的预测",{exact:true}).isVisible(),false);
   await page.getByRole("button",{name:"核对这个时点需要的观测"}).click();await page.getByText(/没有完成预测。请核对时间/).waitFor();
   assert.equal(await singleForecast.isVisible(),false);assert.equal(await page.getByText("下一次观测的预测",{exact:true}).isVisible(),false);
   assert.equal(forecastRequests.length,1);
   await at.fill(stamp(121));await page.getByRole("button",{name:"核对这个时点需要的观测"}).click();
   const newObserved=page.getByLabel(stamp(120)+" · 模型所需历史观测");await newObserved.waitFor();
   await confirmActual();await confirmUnits();await singleForecast.click();assert.equal(forecastRequests.length,1);
   await newObserved.fill(String(count(120)));await singleForecast.click();
   await page.getByText("下一次观测的预测",{exact:true}).waitFor();
   assert.equal(Number(await valueForecast()),await forecastNative(stamp(121),[[stamp(97),count(97)],[stamp(120),count(120)]]));
   assert.equal(forecastRequests.length,2);assert.equal(tableFits.length,oldFitCount);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-forecast-result.png"),fullPage:true,animations:"disabled"});
   const fitCountBeforeMeasurement=tableFits.length;
   await page.getByRole("button",{name:"修改",exact:true}).click();
   await page.getByLabel("用你自己的话写下想法").fill("我要测量不同温度的材料耗能。");
   await page.getByRole("button",{name:"保存新想法"}).click();
   await page.getByRole("button",{name:"给出一个数值"}).click();
   await page.getByRole("button",{name:"表格里的测量值"}).click();
   await page.getByRole("button",{name:"有测量输入，答案还全是空白"}).click();
   await page.getByRole("button",{name:"确认想法"}).click();
   await wait("先安排还没有答案的测量");
   const originalMeasurement=Buffer.from("温度,真实耗能,分组,说明\n"+Array.from({length:80},(_,i)=>[i,"",Math.floor(i/4),"PRIVATE_UNUSED"].join(",")).join("\n")+"\n");
   const measurementRequests=[];page.on("request",r=>{if(r.url().includes("/api/measurement-"))measurementRequests.push(r.url())});
   await page.getByLabel("选择原始未填答案的 CSV").setInputFiles({name:"candidate.csv",mimeType:"text/csv",buffer:originalMeasurement});
   assert.deepEqual(measurementRequests,[]);
   await page.getByRole("button",{name:"只核对原表列名"}).click();
   await page.getByRole("heading",{name:"原表有这些列。"}).waitFor();
   for(const [label,v] of [["温度","number"],["真实耗能","answer"],["分组","group"],["说明","ignore"]])await page.getByLabel(label,{exact:true}).selectOption(v);
   await page.getByLabel("学习样本怎样挑？").selectOption("uniform");
   await page.getByLabel("我确认预测时会实际拿得到这些输入。").check();
   await page.getByLabel("同一对象重复测量时，已经选择其共同分组；若无分组，理解不能验证跨来源效果。").check();
   await page.getByRole("button",{name:"只拟定测量方案"}).click();
   await page.getByText("需要真实测量 16 个答案（原表共 80 条）。",{exact:true}).waitFor();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-measurement-plan.png"),fullPage:true,animations:"disabled"});
   assert.equal(await page.evaluate(()=>document.documentElement.clientWidth===document.documentElement.scrollWidth),true);
   const dMeasure=page.waitForEvent("download");await page.getByRole("button",{name:"下载这份待测记录表（ZIP）"}).click();
   const downloadedMeasurement=await dMeasure,zipPath=await downloadedMeasurement.path();
   assert.equal(downloadedMeasurement.suggestedFilename(),"trialplot-measurements.zip");
   const originalZip=fs.readFileSync(zipPath);
   const filled=JSON.parse(execFileSync(python,["-I","-c",`
import csv,io,json,sys,zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
  assert z.testzip() is None
  plan=json.loads(z.read("plan.json"))
  raw=z.read("measurements.csv")
  assert b"PRIVATE_UNUSED" not in raw and "分组".encode() not in raw
  rows=list(csv.reader(io.StringIO(raw.decode())))
  assert len(rows)==17 and all(r[-1]=="" for r in rows[1:])
  for i,r in enumerate(rows[1:]):r[-1]=str(2*(int(r[0])-1)+1) if i<3 else ""
  f=io.StringIO();csv.writer(f).writerows(rows)
  partial=f.getvalue()
  for r in rows[1:]:r[-1]=str(2*(int(r[0])-1)+1)
  f=io.StringIO();csv.writer(f).writerows(rows)
  print(json.dumps({"partial":partial,"full":f.getvalue()}))
`,zipPath],{encoding:"utf8"}));
   await page.reload();await wait("我们先核对这个想法");
   await page.getByRole("button",{name:"确认想法"}).click();await wait("先安排还没有答案的测量");
   await page.getByLabel("选择原始未填答案的 CSV").setInputFiles({name:"candidate.csv",mimeType:"text/csv",buffer:originalMeasurement});
   await page.getByText("已经测了一些？核对填写后的记录表",{exact:true}).click();
   await page.getByLabel("选择此前下载的记录表 ZIP").setInputFiles({name:"plan.zip",mimeType:"application/zip",buffer:originalZip});
   const measurementFile=page.getByLabel("选择填写过的 measurements.csv");
   await measurementFile.setInputFiles({name:"measurements.csv",mimeType:"text/csv",buffer:Buffer.from(filled.partial)});
   const beforeCheck=measurementRequests.length;
   await page.getByRole("button",{name:"只核对已测量的答案"}).click();assert.equal(measurementRequests.length,beforeCheck);
   await page.getByLabel("这些是我实际测量得到的答案，使用和原计划相同的单位，不是猜测或模型估计。").check();
   await page.getByRole("button",{name:"只核对已测量的答案"}).click();await page.getByText("已核对 3 / 16 个真实答案记录。",{exact:true}).waitFor();
   assert.equal(await page.getByRole("button",{name:"确认全部真实答案，开始本地训练"}).count(),0);
   await measurementFile.setInputFiles({name:"measurements.csv",mimeType:"text/csv",buffer:Buffer.from(filled.full)});
   assert.equal(await page.getByText("已核对 3 / 16 个真实答案记录。",{exact:true}).isVisible(),false);
   await page.getByLabel("这些是我实际测量得到的答案，使用和原计划相同的单位，不是猜测或模型估计。").check();
   await page.getByRole("button",{name:"只核对已测量的答案"}).click();await page.getByText("已核对 16 / 16 个真实答案记录。",{exact:true}).waitFor();
   assert.equal(await page.locator("#mobile-stage").textContent(),"02 · 答案已填齐 · 尚未训练");
   assert.equal(tableFits.length,fitCountBeforeMeasurement);
   assert.equal(measurementRequests.filter(x=>x.endsWith("/api/measurement-run")).length,0);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-measurement-checked.png"),fullPage:true,animations:"disabled"});
   await page.getByRole("button",{name:"确认全部真实答案，开始本地训练"}).click();
   await wait("测量试验有了结果。");
   assert.equal(await page.locator("#mobile-stage").textContent(),"04 · 实测结果与临时模型");
   await page.getByText("用了 8 个答案学习，4 个选择方案，4 个只留到最后核对。没有重新划分记录。",{exact:true}).waitFor();
   assert.equal(measurementRequests.filter(x=>x.endsWith("/api/measurement-run")).length,1);
   assert.equal(await page.getByRole("button",{name:"确认全部真实答案，开始本地训练"}).isVisible(),false);
   const getMeasuredModel=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我的测量模型（ZIP）"}).click();
   const measuredModel=await getMeasuredModel;
   assert.equal(measuredModel.suggestedFilename(),"trialplot-measurement-model.zip");
   const modelTrial=JSON.parse(execFileSync(python,["-I","-c",`
import json,sys,zipfile,hashlib,tempfile,subprocess,pathlib,math
with zipfile.ZipFile(sys.argv[1]) as z:
  assert z.testzip() is None
  assert sorted(z.namelist())==["README.md","input-template.csv","numeric-manifest.json","numeric-model.joblib"]
  manifest=json.loads(z.read("numeric-manifest.json"))
  assert hashlib.sha256(z.read("numeric-model.joblib")).hexdigest()==manifest["model_sha256"]
  with tempfile.TemporaryDirectory() as d:
    z.extractall(d)
    p=pathlib.Path(d)/"new.csv"
    p.write_text("温度"+chr(10)+"90"+chr(10))
    result=json.loads(subprocess.check_output([sys.executable,"-I","-m","agentic_automl","predict-numeric","--bundle",d,"--csv",str(p),"--trust-local-model"],cwd=d))
    assert len(result["predictions"])==1 and math.isfinite(result["predictions"][0])
    print(json.dumps(result))
`,await measuredModel.path()],{encoding:"utf8"}));
   assert(Number.isFinite(modelTrial.predictions[0]));
   assert.equal(tableFits.length,fitCountBeforeMeasurement);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-measurement-model-result.png"),fullPage:true,animations:"disabled"});
   assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
   assert(fs.existsSync(path.join(root,"desk.sqlite")));
   const remaining=fs.readdirSync(root).sort();assert.deepEqual(remaining,["desk.sqlite","desk.sqlite.trialplot"]);
   if(sourceFile){
     const walk=(p)=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(p,e.name)):[path.join(p,e.name)]);
     const prepared=walk(path.join(root,"desk.sqlite.trialplot"));
     const models=prepared.filter(p=>p.endsWith(".joblib"));
     assert.equal(models.length,5);
     const privateModels=models.filter(p=>p.includes("private-trial-"));
     assert.equal(privateModels.length,4);
     const privateTable=privateModels.find(p=>path.basename(p)==="model.joblib"),privateText=privateModels.find(p=>path.basename(p)==="text-model.joblib");
     assert.equal(require('node:crypto').createHash('sha256').update(fs.readFileSync(privateText)).digest('hex'),textArchive.sha);
     assert.equal(execFileSync(python,["-I","-c","import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())",privateTable],{encoding:"utf8"}).trim(),privateArchive.sha);
     assert(prepared.some(p=>p.includes("private-trial-")&&p.endsWith("audit.json")));
     assert(prepared.some(p=>p.endsWith("desk-trial-receipt.json")));
     assert(prepared.some(p=>p.endsWith(".execution.json")));
   }
   console.log(JSON.stringify({browser:browser.version(),desktop:{width:1280,height:900},mobile:dimensions,keyboard_first_focus:"goal-input",onboarding_readiness_explicit_get_only:true,onboarding_no_database_or_training:true,
     steps:["first idea","category","table","review","pause","reload","resume","stale other tab refused","reopen","resume","confirmed environment","source picker","source inputs","source answer declined","reload declined","reset review","three approvals","reload source ready"],
     reduced_motion:true,minimum_button_height:Math.min(...buttons),page_errors:errors.length,external_requests:external.length,only_local_state:remaining,training_started:!!sourceFile,actual_source_prepared:!!sourceFile,actual_plan_saved:!!sourceFile,actual_model_downloaded:!!sourceFile,owner_empty_template_download_and_reimport:true,owner_success_condition_durable_frozen_and_heldout_comparison:true,measurement_worksheet_download_partial_and_complete_recheck_no_fit:true,measurement_separate_confirmed_fit_native_bundle:true,own_csv_roles_saved:true,own_csv_stale_refused:true,own_csv_checked_and_planned:true,own_csv_trained:true,own_csv_model_downloaded:true,table_prediction_units_required:true,table_prediction_native_equal_no_retrain:true,table_prediction_refresh_clears:true,numeric_prediction_native_equal:true,forecast_native_rolling_actuals:true,forecast_offgrid_and_missing_actuals_refused:true,forecast_delayed_real_preview_hidden:true,forecast_error_hides_old_result:true,forecast_preview_keyboard_focus:true,discussion_ui_fixture_only:true,discussion_text_inert:true,discussion_owner_reply_saved:true,discussion_stale_reply_refused:true,earlier_owner_note_restored:true,private_text_audited_and_planned_without_auto_training:true,private_text_trained_and_downloaded:true,text_prediction_native_match_and_no_retrain:true,text_prediction_cleared_on_refresh:true,text_decision_geometry:layout,text_evidence_free_of_writes:true,image_preflight_one_explicit_request:true,image_starter_verified_and_explicitly_audited:true,text_starter_verified_if_fixture:!!textStarterFile,image_report_cleared_on_refresh:true,image_plan_required_explicit_conflict_exclusion:true,image_plan_per_class_counts:true,image_fit_one_explicit_request:true,image_verified_zip:true,image_named_groups_export_and_inference:true,image_prediction_explicit_and_no_retrain:true,image_prediction_reused_image_refused:true},null,2));
 }finally{
   if(browser)await browser.close();
   server.kill();await new Promise(r=>{if(server.exitCode!==null)r();else {server.once("exit",r);setTimeout(r,2000)}});
   fs.rmSync(root,{recursive:true,force:true});
   fs.rmSync(fixture,{recursive:true,force:true});
 }
}
main().catch(e=>{console.error(e);process.exitCode=1});

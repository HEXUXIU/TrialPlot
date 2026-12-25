/* Real Chromium interaction with an installed local desk, no remote sites. */
const {chromium}=require("playwright");
const {spawn,execFileSync}=require("node:child_process");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const assert=require("node:assert/strict");

async function main(){
 const python=process.argv[2]||"python", screenshots=process.argv[3], sourceFile=process.argv[4];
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
   browser=await chromium.launch({headless:true});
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
   await page.getByRole("button",{name:"判断属于哪一类"}).click();
   await wait("模型给出答案时，手里有什么信息？");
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
   await page.getByRole("button",{name:"确认想法"}).click();
   await wait("有没有合适的资料？");
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-source-picker.png"),animations:"disabled"});
   await page.getByLabel("选择自己的 CSV 文件").setInputFiles({name:"example.csv",mimeType:"text/csv",buffer:Buffer.from("长度,宽度,答案,来源\n"+Array.from({length:100},(_,i)=>[i,i+1,"TEST_PRIVATE_ROW_"+(i%2),Math.floor(i/10)].join(",")).join("\n")+"\n")});
   await page.getByRole("button",{name:"将这份表格留在本机"}).click();
   await wait("这张表格里有什么？");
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
   assert(!((await page.locator("#workspace").textContent()).includes("TEST_PRIVATE_ROW")));
   const privateDownload=page.waitForEvent("download");
   await page.getByRole("button",{name:"下载我的模型（ZIP）"}).click();
   const privateFile=await privateDownload;
   assert.equal(privateFile.suggestedFilename(),"trialplot-model.zip");
   const privateArchive=JSON.parse(execFileSync(python,["-I","-c",
     "import json,sys,zipfile,hashlib;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(json.dumps({'names':sorted(z.namelist()),'sha':hashlib.sha256(z.read('model.joblib')).hexdigest(),'guide':z.read('README.md').decode(),'template':z.read('input-template.csv').decode()}))",await privateFile.path()],{encoding:"utf8"}));
   assert.deepEqual(privateArchive.names,["README.md","input-template.csv","model-manifest.json","model.joblib"]);
   assert(privateArchive.guide.includes("自己选择的本地表格"));
   assert.equal(privateArchive.template,"长度,宽度\n");
   await page.getByText("查看本机位置和文件指纹").click();
   await page.getByText(privateArchive.sha,{exact:true}).waitFor();
   await page.getByText("查看本机位置和文件指纹").click();
   if(screenshots)await page.screenshot({path:path.join(screenshots,"desktop-private-result.png"),fullPage:true,animations:"disabled"});
   await page.setViewportSize({width:360,height:800});
   const fittedMobile=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(fittedMobile.client,fittedMobile.scroll);
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-private-result.png"),fullPage:true,animations:"disabled"});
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
   await page.setViewportSize({width:360,height:800});
   await page.emulateMedia({reducedMotion:"reduce"});
   assert.equal(await page.locator(".card").first().evaluate(e=>getComputedStyle(e).animationName),"none");
   const dimensions=await page.evaluate(()=>({client:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth}));
   assert.equal(dimensions.client,dimensions.scroll);
   const buttons=await page.getByRole("button").evaluateAll(es=>es.map(e=>e.getBoundingClientRect().height));
   assert(buttons.every(h=>h>=44));
   if(screenshots)await page.screenshot({path:path.join(screenshots,"mobile-confirmed.png"),fullPage:true,animations:"disabled"});
   assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
   assert(fs.existsSync(path.join(root,"desk.sqlite")));
   const remaining=fs.readdirSync(root).sort();assert.deepEqual(remaining,["desk.sqlite","desk.sqlite.trialplot"]);
   if(sourceFile){
     const walk=(p)=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(p,e.name)):[path.join(p,e.name)]);
     const prepared=walk(path.join(root,"desk.sqlite.trialplot"));
     const models=prepared.filter(p=>p.endsWith(".joblib"));
     assert.equal(models.length,2);
     const privateModels=models.filter(p=>p.includes("private-trial-"));
     assert.equal(privateModels.length,1);
     assert.equal(execFileSync(python,["-I","-c","import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())",privateModels[0]],{encoding:"utf8"}).trim(),privateArchive.sha);
     assert(prepared.some(p=>p.includes("private-trial-")&&p.endsWith("audit.json")));
     assert(prepared.some(p=>p.endsWith("desk-trial-receipt.json")));
     assert(prepared.some(p=>p.endsWith(".execution.json")));
   }
   console.log(JSON.stringify({browser:browser.version(),desktop:{width:1280,height:900},mobile:dimensions,keyboard_first_focus:"goal-input",
     steps:["first idea","category","table","review","pause","reload","resume","stale other tab refused","reopen","resume","confirmed environment","source picker","source inputs","source answer declined","reload declined","reset review","three approvals","reload source ready"],
     reduced_motion:true,minimum_button_height:Math.min(...buttons),page_errors:errors.length,external_requests:external.length,only_local_state:remaining,training_started:!!sourceFile,actual_source_prepared:!!sourceFile,actual_plan_saved:!!sourceFile,actual_model_downloaded:!!sourceFile,own_csv_roles_saved:true,own_csv_stale_refused:true,own_csv_checked_and_planned:true,own_csv_trained:true,own_csv_model_downloaded:true,discussion_ui_fixture_only:true,discussion_text_inert:true},null,2));
 }finally{
   if(browser)await browser.close();
   server.kill();await new Promise(r=>{if(server.exitCode!==null)r();else {server.once("exit",r);setTimeout(r,2000)}});
   fs.rmSync(root,{recursive:true,force:true});
   fs.rmSync(fixture,{recursive:true,force:true});
 }
}
main().catch(e=>{console.error(e);process.exitCode=1});

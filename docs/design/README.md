# TrialPlot design drafts

These are stills, not working screens. Examples are fictional and buttons have no action.
For a short Chinese review, start with [第一次来试田，先看这五张](first-look-zh.md).
For design specifications, see the [research table visual language](TABLE-STYLE.md) for palette, hierarchy, and quiet states.


## Before there is data · phone

![A fictional classroom conversation about whether to sort art scraps by material or reuse](idea-before-data.svg)

The first question uses a painted cardboard scrap to make two plausible goals concrete before asking for any files. Neither answer is selected. The person can answer in their own words; the coordinator does not start until they agree on what to try. This is a static conversation proposal, not a claim about supported data formats or a working app.

## First session · phone

![Narrow phone design: the project board shows status, a local-only decision, and an idea saved for later.](first-session-mobile.svg)

At 360 pixels, the three things worth seeing are what is happening, what the coordinator needs decided, and what can wait. Project progress reads like a short list on the table. The third card keeps a new idea out of the running plan.

The proposal asks only to prepare a local shortlist of rows for review, not to start training. The copy gives the reason, says exactly what will happen, and says that the file stays local. A person can leave the decision untouched and return later. No timer, notification badge, or urgency color. Every status is written out next to its marker.

The draft was inspected at 2×. Representative foreground/background contrast ratios: muted text on paper 6.32:1, muted text on sage 6.07:1, action label 7.69:1. These are checks on the drawing, not accessibility conformance or user-test results. A working implementation would still need the [first-session acceptance checks](../vibeml-usability-gate.md#score-what-matters).


## Model review · desktop

![Static desktop design: the owner reviews an unseen example and can choose to keep a local copy.](review-takeaway.svg)

The review starts with the person's own goal. It compares one prediction to the recorded outcome and says plainly why one hit cannot tell us how often the model misses damage or flags an ordinary return. This draft does not stand in for a representative evaluation; a working screen would need to show goal-specific mistakes across all relevant held-out examples, including failures.

The coordinator offers a local bundle only after confirmation, with no upload or deployment. This story uses fictional return notes to demonstrate the interaction, not a supported input format or shipped export flow. The present CLI trains on numeric CSV features.


## Decision review · desktop

![Static decision review: one rule misses fewer faulty samples and another retests fewer sound samples. Neither meets both limits.](decision-tradeoff.svg)

The same model scores 100 fictional samples; only the rule for flagging them changes. Each shown rule meets one of the owner’s limits, but neither meets both. That does not rule out a better approach. No decision is made by default, and there is no alert or deadline.

This screen shows a **draft decision on validation examples**, not final model performance. Other rules can be explored on validation data. Once an owner confirms the plan, a separate, unseen batch checks the chosen rule and both error counts; that final result must not be used to adjust the rule in the same trial. No live decision control is implemented here.

## Research table · desktop

![The fictional parcel-routing board keeps settled work, the coordinator’s current check, and a later idea on one surface.](research-board.svg)

The board groups cards by what a person can do with them, not by which agent is
working. The coordinator says explicitly that no response is needed now. The
owner’s example check replaces progress percentages with the concrete next
result: which answers matched. A question about parcel shape remains in the
idea column without restarting the agreed work. This is a still, not a live
coordinator or notification system; the underlying example check is available
from the [local parcel tutorial](../../examples/parcel-routing/README.md).

## A first result that falls short · desktop

![A fictional model misses both parcel-damage goals; one coordinator offers to discuss another clue.](first-result-no-signal.svg)

Failure gets the same calm visual treatment as success. Show the owner's two
limits next to the observed counts, say that this trial is not ready to use,
and keep the evidence. The coordinator proposes a conversation, not another
run or a demand for data. A changed plan needs confirmation and a fresh
unseen evaluation batch; the current result stays attached to the old plan.
Nothing is uploaded, exported, or retrained by default. This is a design
still using fictional data, not a user-tested or implemented screen.

## Review a local trial · phone

![Phone design still: review the local plan, example counts and error goals before starting.](local-plan-mobile.svg)

The person sees what the coordinator would do with their examples before it
happens: 18 to learn from, 7 to choose a model, and 7 kept for the final
check. These fixture counts match the local parcel tutorial. Neither a
successful result nor a rerun is promised. Starting, changing the plan and
walking away are distinct choices. The drawing assumes a local runtime
already available, not permission to provision one or send data elsewhere.
It is a design still with no active controls.

## No training setup yet · desktop

![First-visit desktop study: discuss an example now, or check the local machine with no installation.](setup-or-sketch.svg)

An unchecked setup must not block the first conversation. The discussion
agent asks for one example in the person's own words, with no file. The
coordinator owns the separate setup path: first get explicit permission
for a read-only local check; if there is no connected computer, offer
instructions rather than implying one was checked. Show the requested
changes before any installation. No remote runner, container, hardware
provisioning, local check, or discussion interface is implemented by the
drawing.

## A second idea while work is running · desktop

![A running parcel-size trial stays on the board beside an unapproved draft about parcel damage.](idea-beside-running-trial.svg)

The new question gets its own draft and can be discussed without changing
the running trial. The coordinator keeps the old scope, local-only choice,
and unseen evaluation intact. Before a separate damage trial can start,
agree on its example labels, a separate unseen check, and permission to run.
Neither the old final batch nor its scores become tuning material for the
new trial. There is no restart, automatic run, or interruption. This is a
fictional drawing, not a working board.

## Conflicting review examples · phone

![Phone design still: five of six answers match, but one pair with equal inputs has conflicting expectations.](review-conflicting-examples-mobile.svg)

When the same measurements come with different expected answers, keep the
original score visible and explain why it is not yet good evidence. The
coordinator asks one concrete question, without calling the person’s labels
wrong. The finished model, the review file, and the agreed plan are unchanged;
there is no notification or deadline.

The aggregate counts were checked locally on six invented parcel records
with `check-model` (four distinct inputs, two extra copies, one conflicting
input and five matches). The CLI can now locate conflicting record numbers
on request; it does not show the two examples side by side. The local-only
review view is still a design proposal.

## Repeated readings before a trial · phone

![Static phone study: two readings share parcel number 017; the coordinator asks whether they should stay together.](keep-readings-together-mobile.svg)

A repeated number is a reason to ask, not proof of a repeated parcel. If
confirmed, keep each parcel’s readings together across learning, model
selection, and final checking. Use the parcel number only to keep records
together, never as a predictor. If the owner is unsure or the number is
reused for different parcels, ask what identifies a parcel before proposing
an independent check. Leaving it for later keeps the unstarted draft;
confirmation here changes the draft, not permission to train.

The fictional values illustrate the decision. The local CLI can enforce an
explicit group column; this drawing neither detects the column nor runs a
split. A working review should show whether enough distinct parcels remain
and not silently fall back to splitting individual readings.

## Capacity or preference · desktop

![Static desktop design: the coordinator asks whether five unnecessary rechecks is a hard limit for a batch of 30, beside four practice-batch choices.](capacity-or-preference.svg)

A preference (“missing damage is worse”) is different from a limit on
unnecessary rechecks (“at most five ordinary parcels sent back in this
batch”). In this fictional 30-example validation batch, four displayed cutoffs give
(misses, unnecessary rechecks) of (10,0), (7,5), (2,7), and (0,20). Only
(7,5) meets both proposed limits. If each miss costs (c>0) times one
unnecessary recheck, (7,5) can beat or tie (10,0) only at (cge5/3),
and beat or tie (2,7) only at (cle2/5). Neither retuning the cost ratio
nor changing its tie rule can select this feasible option.

The draft proposes asking once on the board, with no default choice. If
the owner confirms a hard limit, a future selection mode would filter
validation choices by feasibility first, explain when none qualify, and
keep the final batch untouched until the rule has been chosen. The current
CLI's `--max-misses` and `--max-false-alarms` **only grade the held-out
result**. Separate opt-in validation limits are available in the
[local tutorial](../../examples/parcel-routing/README.md#make-validation-limits-mandatory).
This drawing does not implement a control or predict future capacity.
For an ongoing workload, confirm the batch unit rather than scaling a count
silently.

**Five total slots is a different scenario.** Of the 10 damaged examples,
every one that was correctly flagged also uses a slot. For the same four
rows shown above:

| Rule | Damaged missed | Unnecessary rechecks | All rechecks |
| --- | ---: | ---: | ---: |
| Never | 10 | 0 | 0 |
| Strongest flags | 7 | 5 | 8 |
| More flags | 2 | 7 | 15 |
| Always | 0 | 20 | 30 |

“Meets both” in the drawing refers only to the two columns shown there.
With at most five **total** rechecks and seven misses, none of these rules
fits. Count the justified work too, then leave the final batch unopened.
See the [paper acceptance case](../vibeml-usability-gate.md#a-capacity-limit-is-not-a-preference).
The current CLI does not select a cutoff by a total workload limit.
For a [separate illustrative mix change](../../benchmarks/local-workflow/README.md#the-mix-of-examples-can-change-which-answer-looks-better),
keeping within-class rates fixed but making large parcels more common
can increase total rechecks while reducing unnecessary ones. That is
scenario arithmetic, not a new batch of observations.

## Neither validation rule fits · phone

![Phone still: neither hard validation limit can be met together, the final batch was not scored and nothing restarts.](no-rule-under-limits-mobile.svg)

Change the [capacity fixture](#capacity-or-preference--desktop) to **at most
6 misses and at most 5 ordinary rechecks**. Among cutoffs respecting the
recheck limit, the fewest misses is 7 out of 10; among cutoffs respecting
the miss limit, the fewest ordinary rechecks is 7 out of 20. Neither is
presented as a recommendation to relax a limit. One button opens discussion,
not training; leaving the card preserves the stopped trial on the board.
No outgoing notification is needed in either case.

Unlike the “first result falls short” screen, this is a **validation stop**:
there is no final score or exported model from the stopped trial. The CLI
already refuses to export an infeasible rule; the side-by-side explanations
and board state in this drawing are not yet implemented. The counts are
from a synthetic case, not evidence of what a future batch will do.

## A local trial is interrupted · phone

![Static phone design: the plan and notes stay on the board after training stops; there is no automatic retry.](trial-interrupted-mobile.svg)

This fixture begins after an approved local run stopped **before a fitted
model was saved or the final batch was scored**, with no verified resumable
checkpoint. Do not guess the cause or imply that training can resume. The
coordinator keeps the accepted plan and notes visible and takes no further
action. Reopening the plan does not consent to a new run. Leaving it alone
preserves the same board state and does not trigger a reminder. If a model
or any final score already exists, show that separate state rather than
using this copy. This is a still, not recovery or checkpoint support.

## Two models, different review batches · desktop

![Desktop still: one model matched 18 of 20 and another matched 24 of 25, on different fictional batches. Neither is chosen as better.](compare-models-desktop.svg)

Keep both observations and the current model instead of promoting the
higher-looking score. The next draft uses the same fresh, independently
labeled returns for both frozen models; each sees only its agreed inputs.
Cases missing a photo are not silently excluded: agree how to handle them
and disclose any exclusions before scoring. Compare the two error types
with their denominators and report whether the batch is too small to
decide. Neither old batch becomes a tuning target. Drafting a comparison
does not run it, alter the training plan, or replace the current model.

The photo model is fictional; TrialPlot's current local path is tabular.
This is a static interaction study, not multi-input or model
management support.

## Take a model to another computer · phone

![Static phone study: the model file matches its saved record, one dependency version differs, and the user can review a separate local setup before installing anything.](open-on-another-computer-mobile.svg)

Separate checking a file from opening it. The board shows a known local
version difference in plain words first, with precise versions underneath.
The coordinator offers a plan for a separate environment, not a global
update or an automatic installation. Keep the existing model and source
project untouched. After explicit approval of any installs or downloads,
verify there that the trusted local model can predict before claiming
portability. A matching manifest does not verify origin or safety: only
load the user's own trusted export. Leaving this state requires no reply.

The version numbers are illustrative. The current
[`check-bundle` command](../../examples/parcel-routing/README.md#check-a-copy-of-your-exported-folder)
can check the file fingerprint and version differences without loading
the model. This drawing does not implement the setup or guarantee that
a different environment can run the model.

## One first trial · storyboard

![Four moments in a fictional parcel project: discuss the intended decision, agree on limits, return to one quiet board, then inspect both kinds of mistake and keep the model.](first-model-storyboard.svg)

This sheet uses the same project across all four states. The discussion
partner makes the idea concrete before asking for a file. The coordinator
keeps one agreement and one board; the people doing the work do not ask
the owner to track their progress separately. The model stays local, a
later idea does not alter an approved trial, and the two agreed error
limits are shown as counts on the final set-aside batch. These counts
are fictional and do not establish confidence in deployment.

A static composition for design review, not four implemented screens.
Read with the [quiet-board acceptance cases](../vibeml-usability-gate.md#the-board-is-not-an-inbox);
a real build still has to demonstrate the handoffs and validate the
interaction with people.

## What exists before the decision? · phone

![A single draft decision distinguishes two measurements available before parcel review from a resolution code written afterward.](before-the-decision-mobile.svg)

Start from the owner's words about when the answer is needed. The
coordinator proposes keeping the two earlier measurements and excluding
the later field, with a reason the owner can verify. Field names alone
do not establish when anything was recorded. Saving changes only the
draft proposal, and the person can correct the assumption or leave
without responding. Training requires its separate approval.

This 360 px static study was inspected at 2×; the 20 text elements fit
and representative contrast pairs range from 5.49:1 to 7.89:1. It does
not implement the interaction or validate accessibility. The
[post-outcome CLI control](../../benchmarks/active-learning/POST-OUTCOME-CONTROL.md)
tests explicit input exclusion, not automatic detection or this conversation.

## How many answers first? · phone

![Phone still: 168 candidate rows contain 48 agreed extra copies, leaving 120 different parcels; the coordinator suggests saving 16 answers in the draft.](label-budget-mobile.svg)

State the ask in the owner's units: 16 parcels to answer about, not 16
rows. Show the original row count and the distinct candidate count
together only once ownership and exact copies are clear. Separate
measurements of one parcel are not automatically copies. The owner can
change the proposed number or leave without responding; saving does not
request labels or start training. These answers are for learning, not
evidence that the model works. Check against a separate batch.

The numbers are fictional. The [copy-budget experiment](../../benchmarks/active-learning/COPY-BUDGET-PROBE.md)
explains why confirmed copies should be collapsed before drawing
requests. It does not establish that 16 answers are enough. This
drawing is a static concept, not a labeling interface or a user test.

## 这列编号是做什么的？ · 中文手机稿

![中文手机稿：负责人请确认编号是查记录用，还是分拣时真的会用到的线索](record-id-mobile-zh.svg)

先说观察，再问用途。“先列普通件，再列待检查件”比“检测到数据泄露”更容易判断。
如果编号只是用来找记录，可以建议在草稿里排除；原表仍保留编号。
如果编号有实际用途，继续问它在什么时候生成、换一批器材后还适不适用。
先放着不会开始训练，也不发催办通知。

卡片中的数据是虚构示例。实际 CSV 预检只给出列位置和提醒，
不会展示这些原始行，更不会自动移除列。设计稿不是已上线的界面。
对应的真实案例见[望远镜数据审计](../../benchmarks/agentic/OPENML-MAGIC-AUDIT.md)。

## 没有合适的数据 · 中文手机稿

![中文手机静态稿：尺寸和签收后的索赔都不能回答包装在出库前是否破损](no-data-mobile-zh.svg)

目标已经清楚，负责人不再问一次，也不偷偷把目标换成尺寸超标或到货索赔。
把下一步写成一句现场能用的问题：“打包时，外包装有破损吗？”两种结果都记录。
这只说明要验证的答案该怎么记；用于预测的测量方式、样本量和单独的检查批次仍待讨论。
用户可以先不做草稿，原想法仍留在研究桌上。留下草稿不意味着开始采集、上传或训练。

这是[无文件评测案例 D](../../benchmarks/agentic/NO-FILE-DEVELOPMENT.md) 的静态画面；
两份记录都是虚构的。没有接入真实目录、表单或训练界面。

## 原话和草稿放在一起 · 中文手机稿

![中文手机静态稿：同一张研究桌保留用户原话和负责人理解，明确外箱裂口是目标、尺寸不是依据](intent-readback-mobile-zh.svg)

对于已经表达清楚的想法，优先把原话和理解放在同一张看板，不再弹出问答。
「看什么」「不以什么为准」要一起写；只有关键词的摘要容易丢掉否定。
用户可以改说法，也可以先走开。不回复不等于同意。改草稿不等于授权，
只有在另行审阅输入、验证办法和影响后才可以启动。若目标确实不明，
在看板留一个具体问题，而不是擅自安排行动。

这是对[否定句反例](../../benchmarks/agentic/NO-FILE-DEVELOPMENT.md#challenge-the-unchanged-matcher)
的设计回应，不是阅读能力修复。画面展示的是应有的正确理解，并不是系统
当前能稳定识别否定的证据。静态稿无操作，也未做用户测试。

## 回到研究桌 · 中文手机稿

![中文手机看板：原试验只显示结果和限制，破损想法仍是一张独立备忘](return-to-board-mobile-zh.svg)

隔一段时间回来，不用读聊天记录：第一行交代当时想做什么，第一张卡
交代这轮发生了什么。一个具体的漏报比一个百分比更容易判断；小样本
成绩不表示能投入使用。唯一显眼的入口只是打开结果，不会触发新一轮。
负责人把普通完成放在看板上，不推通知、不加未读数，也不催人去看。
尚未商量的破损想法单独保留，不改尺寸试验的目标或数据。

画面中的结果是虚构的，不是 TrialPlot 的模型成绩。静态稿不表示运行、
持久化、控制焦点或提醒机制已经实现；验收见
[研究桌不是收件箱](../vibeml-usability-gate.md#the-board-is-not-an-inbox)。

## 两版怎样判得不一样 · 中文手机稿

![中文手机静态稿：同一批 40 件包裹上，第二版少漏 3 件破损，但多复检 4 件完好的包裹](compare-errors-mobile-zh.svg)

这张结果卡承接[不同批次不能比](compare-models-desktop.svg)：两版模型
使用同样的输入列，比较的是完全相同的一批新包裹，不把准确率变成排行榜。
12 件破损中，8 件都找到了、3 件只有第二版找到、1 件都漏；
28 件完好中，22 件都放过、4 件只有第一版放过、2 件都误报。
所以分歧有 7 件，两个模型都判错的另有 3 件。看分歧只是入口，
正式复核不能省略两版都错的例子。

和只给总分相比，分开写出漏掉和多查的件数，让用户能按自己的复检能力讨论取舍。
打开例子不会重训、替换或部署；略过也不会触发通知。卡片是虚构静态稿，
不是实际模型成绩或上线界面。

[看一条分歧的手机稿](one-disagreement-mobile-zh.svg)承接这七个例子：
一件实际完好的包裹，第一版判完好、第二版建议复检。把人工记录和两版
判断分开，不编理由、不暗示该换版，也给两版都错的三件留了入口。
现有 CLI 能输出计数，并可选择显示分歧、各自独对及两版都错的记录编号；
这张样本卡、结论与返回动作仍是虚构设计，没有上线或真人测试。

## 只有一窑出现过针孔 · 中文桌面稿

![中文桌面静态稿：六件有针孔的作品来自同一窑，负责人保留原目标，并可留下采样便签](one-batch-only-desktop-zh.svg)

这是给非技术使用者的同一类问题：模型目标是认下一窑，不能拿同一窑的
作品分别学习和检查，再用高分假装验证过。先说“缺另一窑的针孔例子”，
而不是报错代码；没记录到和确定没有不是一件事。不追问已有结论，
不为获得分数改目标，也不要求专门开窑。便签只记将来本来会做的采样，
不承诺多一窑就够。原方案留在草稿，不回复也不安排提醒。
用户另行提出改为只检查本窑时，那是新问题，需要另行确认。

画面用虚构陶艺样本。技术类比见
[Shuttle 按时间值分组的审计](../../benchmarks/agentic/OPENML-SHUTTLE-AUDIT.md#can-a-different-split-keep-time-values-separate)；
静态稿并不表示系统能识别窑次、自动推断分组、解读图像或持久化便签。

已验证的命令行对应项：`check-csv --group-summary --group-column`
可以本地统计每类答案最少来自几组，不必先做切分，也不输出组编号和标签。
它不会知道某组代表一窑，或替用户决定后续怎么采样。详见
[分组概览](../../examples/parcel-routing/README.md#count-groups-without-making-a-split)。

## 这几格，是没量吗？ · 中文手机稿

![中文手机静态稿：48 块木样中有 7 块没填含水率，空格不等于实测为零](missing-measurement-mobile-zh.svg)

围绕“晾干后会不会裂”只问一句领域内的问题，不要求用户决定怎么填表。
计数按受影响的木样，而非按空格数；问题只指含水率，不展示样本内容。
两个范例都不预选，也可说明这些记录混有不同原因、含水率不适用，
或自己并不确定。回答只记便签；不自动填零、删样本或开训。不回答也不催。
如果后续需要改变目标或处理数据，负责人先把新方案说清楚再等确认。

48 和 7 都是虚构数字。场景动机来自
[APSFailure 审计](../../benchmarks/agentic/OPENML-APS-AUDIT.md)：只保留
完整行会改变样本分布；这并不表明木样有同样的偏差。此稿不是缺失值支持、
样本存储或通知行为的实现。

## 表格变了，计划还在 · 中文手机稿

![中文手机静态稿：启动前发现文件和确认时不同，任务没有开始，旧目标和标签上限保留](file-changed-mobile-zh.svg)

只在用户试图开始时显示这个状态。不用警报色，也不把之前的确认当成
“同意以后所有版本”。内容变了不等于知道哪条记录变了，不能假报差异，
也不能暗示文档坏了。打开新表概览只做本地检查，不训练、不覆盖旧计划。
要使用新表须重新看计划、重新确认；不操作也不发提醒。若用户只是改了
换行或保存格式，仍只说明文件字节不同，不声称样本内容一定变了。

例子和界面是虚构的。实际已有的功能是
[本地草稿的文件校验](../../examples/parcel-routing/README.md#review-a-proposal-before-starting)：用旧草稿运行
时，文件指纹不符会在训练前停止；这张卡和“看新表概览”交互尚未实现。

## 按规定分，还是预测现场情况？ · 中文桌面稿

![两张并排的讨论卡：一张核对用户提供的 60 厘米分流规则，一张讨论怎样预测箱子卡住](rule-or-model-desktop-zh.svg)

用户说的两件事值得分开：照制度分流有明确答案，预测能否通过要看实际发生
的事。优先用最简单的方法回答前者，并用边界例子让用户检查它；不偷偷
把后者也改成同一个目标。若用户想训练，现行规则可以在同一批**仅用来检查**
的新例子上做公平对照，但必须先确认两种方法要预测同一个实际结果。

两个入口平等，都只是继续讨论。用户可以两个都选、用自己的话重讲、或先离开；
负责人不擅自否决模型想法、不上传数据、不开始训练。画面是演示，不表示
已有自动规则提取、现场卡住预测、或协议确认功能。

[两个虚构目标的本地对照](../../benchmarks/agentic/RULE-OR-MODEL-DEV.md)
复跑了三种方案。规则可以准确重现自己定义的分流答案；对虚构的卡箱结果，
应比较的是实际相关的开口规则，并同时看遗漏和多拦。它不是界面测试或真实设备评估。

## 这栏在寄出前看得到吗？ · 中文手机稿

![手机静态稿：包裹重量在寄出前已有，破损原因记录的时间仍要向用户确认](available-before-prediction-zh.svg)

不要求用户懂“泄漏”这个词。负责人先把使用模型的时点说清楚，再问这栏
在那个时点是否可见。相关或好猜不等于确认是事后填的；用户可以说不确定
或说明只有部分情况下可见。确认是事后记录时，建议不把它当输入，
原表保留，任务答案另外指定。答了只记便签；真正改试验方案须再确认。
未答也不会自动删列、训练或发提醒。

画面是虚构的静态讨论卡。实际
[钢板候选审计](../../benchmarks/agentic/OPENML-STEEL-AUDIT.md)发现
六个结果列已隐含二分类答案；这个例子说明为何要问列从哪里来，不表示
试田已经能从名字推断时点，或找出任意组合泄漏。现有命令行接受用户显式
排除的列，静态稿不调用它。

## VibeML 中文封面 · 静态宣传稿

![TrialPlot 试田：把自己的点子，种成自己的模型。](vibeml-editorial-cover-zh.svg)

这张 1200 × 628 的宣传草稿把「想试的问题」放在「我的模型」前面。
正文说明要用新例子检验，而不承诺模型一定可用；页脚明确区分产品愿景和
现有的本地表格分类。右侧是插画，不是产品截图。没有替换现有仓库封面或发布到其他渠道。

## 列名相同，量法未必相同 · 手机

![手机静态稿：原来的长度用厘米，新表只写长度，负责人请用户确认单位](same-columns-different-units-mobile-zh.svg)

表头一致只能说明拼法相同，不能确认数值的含义。这个虚构例子中，训练时的厘米
来自用户的旧便签，不是从列名猜出来的。选择厘米或毫米都只记在草稿里；用户也能
填其他单位或晚点回来。即使确认了毫米，仍要先另行确认怎么换算，再决定是否运行。
不改源表、不跑预测、不发提醒。这是静态稿，现有 CLI 不会从数字猜单位。

## 公开样例不替换用户的问题 · 桌面

![桌面静态稿：公开小麦样例只演示区分品种；发芽问题继续独立讨论](public-example-or-own-question-zh.svg)

左边只看公开 [UCI Seeds](https://doi.org/10.24432/C5H30K) 样例的说明，
不是许可下载或开始训练。右边从种皮裂开但还看不到芽尖的例子聊答案的定义；
不要求先选照片或表格，也不暗示已支持图像训练。两条路都不预选。原问题仍
在桌上，不因用户练手、离开或不回复而被覆盖。此稿没有实现数据搜索或下载界面。

## 一次纠正，不惊动整张研究桌

[四格分镜与纸上验收](quiet-correction-zh.md)把分散的稿子串起来：
保留原话、发现错误、原地改正、拒绝旧确认，另一件工作照常。
它与[已跑通的中文终端流程](../first-parcel-zh.md)是两份独立交付。

## 把模型带走，把记录留在桌上

[中文交接整理页](handoff-copy-zh.svg)是静态设计稿。用户先看本地副本
该放什么，而不是从“导出”直接跳到分享：模型、厘米单位说明和两个
虚构核对样例可以一起带走，原表、逐条答案和讨论记录不随包复制。
不打包原表不代表已检查模型是否记住训练内容；核对样例能运行也不代表模型准确。
此稿没有生成副本、发送或设置权限；它不表示现有导出会自动附样例。

## 总数相同，两窑结果却不一样

[中文手机静态稿](same-total-different-batches-mobile-zh.svg)让用户先看到
第 7 窑和第 8 窑的方向相反，而不是把同为 15/20 当成两个模型等价。
两版用同一批新作品，画面没有暗示新版已替换旧版。样本少，也不知道窑次是否
解释了差异；便签只留下下次用同批作品复查的安排，不会训练、换版或催人。
数字是虚构的，不代表分窑报告、自动选版或界面交互已实现。

## 收到的模型，先不打开

[中文手机静态稿](received-model-mobile-zh.svg)区分核对文件与运行模型。
即使文件和清单一致，也不提供「照样打开」入口。想了解输入格式，可用单独
拿到的纯文本，不展开模型或档案，不要求用户上传自己的表。
没有文字说明时，可以原样留在研究桌；其他任务照常，不发送消息或催办。
这是静态稿，不表示有收件箱、文本导入、安全检测或第三方模型加载功能。
现有本地 `check-bundle` 可核对模型字节和环境版本，但不加载模型。

## 观察有了，答案还没到

[中文桌面静态稿](first-observation-before-labels-zh.svg)区分观察与答案：
虚构育苗记录已有 24 片叶子，但没人复查次日结果。空白不能当「没卷曲」，
也不是把任务判成无解。负责人只问一个会改变答案的问题，等用户约定
再留一张复查便签；选择稍后不会建任务、训练、猜标签或发提醒。
少量复查先用来试判定标准，不把它包装成训练数据已经够。
当前本地流程仍要求已有答案，不表示已实现采样、标注或叶片模型。

### 检查停下，草稿留在桌上

![中文手机静态稿：原表没有查完，原草稿保留；有更多内存后重查原表，或用小副本另开试验](check-paused-memory-mobile-zh.svg)

这是预检失败，不是训练中断。看板只需一条平静的说明；不自动重试、换表、上传
或发通知。没有把小副本查通过说成原表通过。终端已能报告内存不足且未开始训练；
保留看板卡片与返回研究桌是静态设计，不是已上线功能。

### 表没变，留到最后的例子变了

![中文手机静态稿：两次都留 16 条，只有 8 条相同；这轮未训练，可先看新草稿或返回研究桌](review-changed-split-mobile-zh.svg)

数字取自[分组复验的虚构数字表](../../benchmarks/local-workflow/README.md#a-version-change-can-move-held-out-examples-without-changing-counts)
（种子 17，同一份表、同样条数，最后检查记录交集为 8）。圆是保留的同一批记录，
空心方块是原草稿中被换掉的记录，实心方块是这次新增的记录。两行各 16 个符号，
不展示内容、记录号或答案。这不是准确率，也没有在暗示哪个安排更好。

只有实际知道交集时才显示「8 条换了」；目前 CLI 只校验是否有变化，不会
输出交集或绘制看板。未知时的显示文案可用「留出的记录与草稿不同」，不猜数量。
「看新草稿」不开始训练；返回不接受新计划、不通知、不再次尝试。

### 第一次看中文草稿

![中文手机静态稿：16 条学习、7 条比较、7 条最后检查、2 条本轮不用，尚未开始](local-plan-mobile-zh.svg)

这张在[五张上手路线](first-look-zh.md)里使用中文界面；原英文稿保留。
16 / 7 / 7 / 2 来自[终端中文示例](../first-parcel-zh.md)中同一份虚构包裹表
和 16 条训练预算。画面不是运行截图。不会因看草稿就开始，也不把这个
示例的样本数作为通用建议。

### 在手机上整理本地模型副本

![中文手机静态稿：把模型带走，原表和讨论不随副本复制](handoff-copy-mobile-zh.svg)

[中文五张上手路线](first-look-zh.md)最后一张，桌面稿仍见
[模型交接](handoff-copy-zh.svg)。把「带走」和「留在研究桌」分开，先看清再决定。
此包裹示例只填长度和宽度（厘米），与实际导出的输入列一致。
功能上目前只有本地命令导出和重载；照着中文终端示例可以另外检查两件虚构包裹，
不会把它们自动附给副本，也不代表准确率。图上没有发送入口。

### 主动停下，草稿还在

![中文手机静态稿：保存时主动中断，草稿和原表不变，不重跑](trial-stopped-by-you-mobile-zh.svg)

比[未知原因的早期中断](#a-local-trial-is-interrupted--phone)更具体：这个场景
已知是用户主动停下，并确认本轮没有保存新模型或可用结果。不猜测最后一批
是否已经算过，也不暗示能接着刚才的位置继续。未核对输出时，不显示
「已经核对」；如果找到了完整结果，留在桌上供查看，不用同一张空结果卡。
现有终端只提示检查输出目录，不会自动判断这些看板状态。没有实际上线界面。

## 再看四件包裹 · 手机

![中文手机静态稿：已答的十二条不用重填；还需要判断四件包裹。可以只看，也可以稍后回来。](reuse-answers-mobile-zh.svg)

这是[用户精力演练](../vibeml-usability-gate.md#owner-effort-is-not-the-size-of-the-training-set)里的第一次回访。
把“用了多少答案”和“现在需要您做什么”分开。不显示总预算、
其他试验的劳动或独立评估的判断；这些留在试验记录里。
这是看板上的一张便笺，不是推送。查看并不提交答案；填完仍需另行决定
是否开始训练。静态稿不能验证实际交互或减轻了多少负担。

## 这批 7 件，都判对了 · 手机

![中文手机静态稿：模型在留出的七条例子中答对七条，画面也给出固定猜大件的三条和只试了七件的限制。](parcel-first-result-zh.svg)

数字来自包裹示例的一次本地试验，不是占位数字。训练集有普通与
大件各八条，此时默认对照按标签排序，固定猜大件，所以在同一批
七条里对三条；若反过来一律猜普通件，则对四条。它不是强对照。
只报告这批样例；真实人用的新批次、交互和后续训练都未验证。
复现这组数字（默认种子 17，使用一个新目录）：

```sh
python -m agentic_automl run --csv examples/parcel-routing/training.csv \
  --target route --goal 'Route parcels' --budget 16 --batch-size 8 \
  --learners logistic --output new-parcel-result
```

## 大件有明确的分界吗？ · 手机

![中文手机静态稿：把原来预留的七件和另查的八件分开，问用户现场是否已有明确规则。](boundary-discussion-mobile-zh.svg)

接在[首轮结果](parcel-first-result-zh.svg)之后：同一次固定配置中
预留样例 7/7，另查的分界样例 4/8，两项不混成准确率。数字可按
[包裹难例教程](../../examples/parcel-routing/README.md#a-perfect-small-result-can-miss-the-decision-boundary)复跑。
讨论者不擅自把这个虚构规则套进用户的项目。有明确规则就先核对规则；
需要看现场才知道，就先请用户指出难例。两条都只发起讨论，不预选，
不改先前试验，不重训。负责人仍需单独确认下一份方案。
这是静态稿，不是已实现的复核、训练或通知功能。

## 软木，模型没见过 · 手机

![中文手机静态稿：纸板与软木的预测相同，但软木没在拟合中出现，建议先人工看。](unseen-material-mobile-zh.svg)

来自[美术教室的本地练习](../../examples/art-materials/README.md)：
一次实跑两条都输出「先整理」，拟合的类别列表包含纸板、不包含软木；
两个答案都没人工核实。只有能确认拟合记录里没有一种材质时，才能写
「没见过」；只有列名合格或不知道学习过哪些类别时，不做这个断言。
便笺与训练分开；没有自动拦截、重训或发布。CLI 目前只给预测，这张
手机稿上的提示和操作都未实现。

## 包裹分拣研究桌 · 中文桌面

![中文桌面静态稿：同一版模型在常规留出例上对 7/7、在另挑的边界例上对 4/8，另一个想法单独留在备忘。](parcel-research-table-desktop-zh.svg)

两块结果来自[同一份本地包裹练习](../../examples/parcel-routing/README.md#a-perfect-small-result-can-miss-the-decision-boundary)，不是两版模型比赛，也不把两组样本混成一个分数。负责人先说此刻不需要做什么；「看分界处错了哪些」只会打开结果，「接着聊这个想法」只会恢复讨论。不存在一键重训或发提醒。这是桌面静态图，不代表界面已上线。

## 满分，为什么不能用？ · 手机

![中文手机静态稿：打包时只有长度，复检状态随后才有；同样样本的练习统计分别是 100% 和 52.5%。](after-review-result-mobile-zh.svg)

这里不是让用户判断谁赢了，而是把「什么时候知道」排在分数前面。数字来自[五组虚构包裹的本地对照](../../benchmarks/local-workflow/README.md#a-held-out-score-can-still-use-tomorrows-answer)：每组两种做法使用相同记录，两个类别在留出集各半，所以图上的分数也等于答对比例。用户确认过字段记录时间才可用这段结论；只看到提示时，应先问何时能拿到该字段。两份结果都保留，讨论与训下一版分开。这是静态图，不是会自动暂停或重训的功能。

## 同一张表，另一种读法 · 桌面

![中文桌面静态稿：同一张表，两份草稿，一处变化。长度仍按数字读，包装代号改按类别读，训练没有开始。](review-column-role-desktop-zh.svg)

取材于[草稿回归用的虚构样本](../../tests/test_proposal.py)：只改第二栏的读法，两份草稿的原表和留出记录指纹一致，列用途不同，旧草稿不会继续。界面用「包裹长度」「包装类型」说明差别，不用指纹、类名或分数。图中保留两份草稿，查看和训练是两件事；没有自动切换或通知。这是静态设计，当前 CLI 只会拦下变更，不提供这种并排界面。

## 先记下原表里的位置 · 手机

![中文手机静态稿：折痕数读不成数字，记录从原文件第4行开始、在第5列。原表不动、训练没开始，可以稍后处理。](locate-input-cell-mobile-zh.svg)

复自[混合输入的定位测试](../../tests/test_categorical_csv.py)，换成中文美术练习的字段：前一条备注里确有换行，下一条是数据记录 2，却从原文件第 4 行开始。这里沿用混合表检查的文件行号，不把行号错当表格软件的左侧序号，也不承诺检查过余下数据。仅在本地读到匹配表头时才显示「折痕数」，不回显单元格、不自动补值或通知。操作按钮为静态设计，未实现。

## 旧模型还没核对 · 手机

![中文手机静态稿：找不到旧导出的核对记录，不能判断副本是否是原版，保持试验不动，首选回研究桌。](old-model-unverified-mobile-zh.svg)

和[收到别人给的模型](received-model-mobile-zh.svg)不同，这是自己以前的导出。
[当前本地检查](../../tests/test_bundle_check.py)确实会返回未记录指纹，
不读取新表、不加载模型。这里不用「通过」或「文件坏了」来替代「不知道」。
「看看要找哪两个文件」是查看说明，不自动搜索或上传；原导出也没有核对
记录时，停在未核对，不自己补一张证明，不自动重训。静态设计，没有交互或提醒。

## 五个总名额 · 手机

![中文手机静态稿：少查一些会多漏；只查最明显的要占 8 个复查名额，虽然其中只有 5 件不必查。](five-total-rechecks-mobile-zh.svg)

接在[已确认总名额的纸面验收](../vibeml-usability-gate.md#a-capacity-limit-is-not-a-preference)之后，
不是问用户同一个问题第二次。「接着聊」可以探索别的做法，不会改已经定好的上限，
也不会为显示结果而打开最后一批。这是 30 件虚构练习批的静态稿，不是经过真人验收的界面。

### Return after neither cutoff fits the limits

[Chinese desktop board](limits-return-desktop-zh.svg). Continue the fictional
five-slot review: no cutoff fits both limits. When the person comes back,
the coordinator's note says what was not done. The new attempt remains a
record, not an exported model; a previous model, if present, retains its own
record and has not passed the new limits. Both actions open records, not
training. This is a static continuation, not a working history or notification
system.

### Does that score answer the next-batch question?

[Chinese mobile result](later-batch-result-mobile-zh.svg) from the
[fictional shift probe](../../benchmarks/local-workflow/batch-shift-probe.json).
Both checks have 64 examples, but the mixed check includes six old
batches. The later-batch check asks a different question rather than
changing how the same 64 examples are scored. Returning to the board
does not rerun, schedule, or authorize anything. This mock does not
add chronological splitting to the product.

### When the fixed answer does better

[Chinese desktop result](fixed-answer-check-desktop-zh.svg) reads the
[fixed-answer replay](../../benchmarks/local-workflow/later-batch-fixed-answer.json).
The same saved model is shown under stable and reversed fictional rules:
the result names both the limits of the stored model and the misses from
the fixed answer. It does not treat the fixed answer as a replacement or
ask for an immediate decision. This is a static mock, not a live result
viewer.

### One rare example is not enough evidence

[Chinese desktop discussion](rare-cases-desktop-zh.svg) draws on seed
601 of the unchanged cluster-center arm in the
[synthetic hidden-rare probe](../../benchmarks/active-learning/rare-first-batch.json):
one of 20 acquired labels was rare; none of the 200 independently
drawn rare evaluation examples was recognized. The overall balanced
score would obscure that result. The mock deliberately asks about a
domain clue, not an algorithm or an immediate request for more labels.
The two discussion entries are unselected, nonexclusive ideas, not
permission to collect records, add features, or retrain. A return to the
board preserves the previous trial and makes no notification. Static
design only; no actual interaction or human usability validation.

### First suggestions before any answers

[Chinese mobile design](first-answer-suggestions-mobile-zh.svg) shows the
actual installed `plan-labels` example: twelve invented parcel
measurements, four representative suggestions. The tool returned
records 6, 11, 8, 3 with physical starting lines 7, 12, 9, 4; the
mock sorts them only for locating the rows in the original file.
Neither order is a priority or a decision to label. No answer values
or measurements are exposed. A changed source file would require
reviewing the suggestion again; the CLI reports the source fingerprint
but has no partial-answer import or automated resume yet. The
discussion entry leaves space for domain-specific rare cases and
does not change the budget, label the examples, or train anything.
This is a static design, not an implemented interaction.

### Returning with only some of the answers

[Chinese mobile return](partial-answers-mobile-zh.svg) follows the
first-suggestions mock using the local `check-label-answers` example:
the unchanged fictional source and its separate edited copy produced
completed records 6 and 11, remaining records 3 and 8. The four rows
are displayed in source order with neutral status words rather than
an overdue badge, a countdown, or a completion target. The check
verified record identity and answer presence, not correctness.
Neither returning to the board nor discussing the answers imports
them or starts training. The CLI currently only verifies the copy;
the board, controls and conversation shown here are static design.

### Keep the answered subset separate from learning and checking

[Chinese desktop board](answered-subset-board-desktop-zh.svg) draws on
the actual fictional parcel example for the explicit local
`export-label-answers` command: records 6 and 11 exported into a new CSV,
original unchanged, two others not filled, no training. It distinguishes
a saved subset, a model that has not been trained, and independently
chosen checking examples that have not yet been specified. No score is
invented. "Discuss how to check" opens a possible domain conversation,
not approval to collect, upload, or train. This board and its control
are static; the CLI can export the checked subset, but does not yet
implement a separately held-aside active-labeling training/evaluation
session or this interaction.

### Account for all answers, not just the fitted ones

[Chinese mobile annotation ledger](answer-ledger-mobile-zh.svg) is
grounded in the [complete fictional replay](../../benchmarks/local-workflow/answer-to-model.json).
It counts 84 simulated answers, not merely the 32 training labels:
60 acquired candidate answers (32 training, 12 model selection,
12 internal holdback, 4 outside those counted uses) and 24 separately
checked examples (22 matches, 2 disagreements). The four outside
counts are not described as unread; labels may have been consulted
to form the split. The colored segments are proportional to the 60
candidate answers, each also labeled numerically. The two disagreements
do not trigger a new training run or ask the user to hurry. This
static view does not claim real user accuracy, independent sampling,
or implemented interaction.

### Clarify overlapping review examples without deleting them

[Chinese mobile sample-source question](review-overlap-mobile-zh.svg)
uses an actual `check-review-separation --locate-overlaps` result on the
fictional 12-row first-answer candidate CSV and a two-record review CSV.
Candidate record 3 starts at physical line 4; review record 1 starts at
line 2. Their two named numeric measurements are exactly equal.
No group ID was supplied, so neither common physical identity nor
independence can be inferred; the coordinator asks the person instead.
The three equally styled options are unselected, including a way to leave
the question on the board. Picking any answer would only inform a later
discussion, not remove data or start training. The other review record
has no exact match, which does not prove its independence either.
This is a static visual specification; no interaction was implemented.
The example can be replayed locally:

```sh
printf 'length_cm,width_cm,route\n15.0,9.0,standard\n55,32,oversize\n' > /tmp/trialplot-review-example.csv
python -m agentic_automl check-review-separation --pool examples/parcel-routing/first-answers.csv --review /tmp/trialplot-review-example.csv --feature-column length_cm --feature-column width_cm --locate-overlaps
# Expected exit: 2; one exact matching measurement in each table.
```

### Show why the next two answers are suggested

[Chinese mobile continuation map](next-coverage-mobile-zh.svg) uses the
actual 12 fictional parcel measurements. A user who has already answered
records 6 (standard) and 11 (oversize) can keep both answers without
re-entering them. The optional marginal-coverage method suggests records
3 and 8; the other eight unanswered records remain untouched. The
scatterplot shows actual lengths and widths in centimetres (not the
standardized distance space used by the planner). Color and shape distinguish
retained answers, suggestions, and untouched records; the two suggested
measurements are repeated as text. Coverage of measurements is not
evidence that the model will improve or that a rare answer has been found.

The two actions are static design only. Reviewing the proposed records
would not commit answers or train a model. Leaving them on the board
would not cause reminders. Changing a suggestion would require an explicit
new plan; individual record editing is not implemented in the CLI.
Replay the actual selection locally:

```sh
awk -F, 'NR==7 {print $0 "standard"; next} NR==12 {print $0 "oversize"; next} {print}' examples/parcel-routing/first-answers.csv > /tmp/trialplot-continued-example.csv
python -m agentic_automl plan-labels --csv /tmp/trialplot-continued-example.csv --answer-column route --feature-column length_cm --feature-column width_cm --budget 2 --continue-existing --method marginal-coverage
# existing_answered_records: 2; suggested records: 3, 8; training_started: false.
```

### A scientific project can pause without losing its answers

[Chinese desktop research table for pulsar candidates](pulsar-answers-desktop-zh.svg)
uses the uniform arm of the [real archived HTRU2 handoff](../../benchmarks/local-workflow/htru2-model-handoff.json):
60 checked and exported recorded answers, 54 negative and 6 positive.
The local workflow refused to begin training because it requires at least
eight distinct measured-input records per answer category. At least two
more confirmed positive records are needed to clear **this** check;
two additional requests may not yield them. Different measured inputs
are not proof of different physical sources. There is no saved model or
model score for this arm, and no automatic new acquisition.

The coordinator asks whether there are already confirmed examples and
invites a discussion about their origin and measuring conditions, or
how to screen another batch if none are available. These choices are
not approval to import records, ask for more labels, weaken readiness
checks, or train. The equally available quiet option leaves the question
here without reminders. The answer subset is saved locally during the
replay, not permanently hosted in a board; the static card shows how a
future persistent workspace should retain that work. Another method's
successful model is not silently substituted for this failed attempt.
No interactive board, user study, or astronomy deployment was implemented.

### A saved scientific model is not necessarily a good screening tool

[Chinese desktop scientific review](pulsar-review-desktop-zh.svg)
shows the **other, representative-selection arm** of the same
[local HTRU2 handoff](../../benchmarks/local-workflow/htru2-model-handoff.json).
The finished model was exported and its bundle was unchanged by review.
On 3,580 previously reserved measurements there were 328 recorded pulsar
candidates and 3,252 other signals: 256 found, 72 missed, 3,210 correctly
excluded and 42 false alarms. If used exactly as evaluated to flag
candidates for follow-up, the review queue would contain 298 records,
not all 3,580. This is not a claim about actual astronomer time.

The two bars normalize separately by recorded answer category; their
lengths are not proportional to each category's overall prevalence.
This makes the 72 missed candidates visible despite the high overall
match count. An always-negative rule could match 3,252 records without
finding any candidate. The card deliberately does not show a headline
accuracy or let the coordinator choose a threshold on these review
answers. It asks whether missing candidates or follow-up effort is the
user's priority. The two discussion paths and “leave here” are not
approval to adjust the model, retrain, purchase labels or repeat the
evaluation; any new choice must be agreed and checked on fresh data.
This same-table development fold has no verified independent physical
source identities or new-sky/device measurements. The previous uniform
arm did not train and has no comparable score.

This is a static review-state draft. Viewing individual error records
and the discussion/board actions shown are design intentions, not
implemented UI. Counts and bar geometry were checked against actual
recorded confusion outcomes; the 1,100 × 780 render was visually
inspected, all 30 text elements fit without overlap, four action targets
are at least 44 pixels high, and the checked text-color pairs have
contrast ratios at least 5.70:1. No participant study has been done.

### A numerical prediction can be better on average and still biased

[Chinese desktop numerical result card](numeric-bias-desktop-zh.svg)
uses the actual saved model in the [00:30 Energy Efficiency replay](../results/sota-week-verification-2026-12-24.md#0030-checkpoint-first-bounded-numerical-training-and-handoff),
not the earlier four-fold study. The 128 reserved results come from
two simulated geometry groups which were absent from fitting and
validation. All 128 predictions were **higher** than the recorded
heating-load response, although the selected model's average
absolute error (4.77) was smaller than the fixed training-median
reference (14.03). The mean signed error was +4.773288 and maximum
absolute error 13.091372 on this exact review. This exposes what an
overall improvement alone hides.

The chart includes one SVG point per recorded comparison, not
fabricated samples. The two axes use the same 10–40 range and scale;
the diagonal is equality. Each point is placed at
`(103 + 10*(observed - 10), 620 - 10*(predicted - 10))`.
The solid green points and outlined brown points distinguish the
two withheld geometry groups (64 each); points may overlap.
The card states the numerical scale without inventing a physical unit.
The coordinator asks whether directional error matters for the
user's specific idea and whether a new independent check is needed,
not whether to automatically retune on the already-viewed review.
The current exported model stays unchanged; discussion does not
commit more simulations or retraining.

Verified all 128 plotted positions against the source/reloaded model's
actual predictions and recorded targets (within SVG decimal rounding),
40 nonoverlapping text bounds, three 48px action targets, rendered
1100 × 800 visual inspection and checked text contrast ≥5.69:1.
This is a static design for a future result board; no clickable UI or
human usability study is claimed. The numerical CLI exists on the
development branch, not the main release. There is no claim about real
buildings or an independent field evaluation.

### Before the experiment: how close is close enough?

[Chinese mobile tolerance discussion](numeric-tolerance-mobile-zh.svg)
starts with the research intent, not a loss function: is the aim to
choose which building layouts merit more simulation, or to estimate
each value closely? Three explicitly **invented**, unsigned
prediction differences (1, 1 and 10) illustrate why mean distance
(4) and the largest distance (10) may tell different stories.
The bars share a zero baseline, with lengths of 6.8 pixels per unit.
They are not the actual Energy Efficiency results, nor recommended
limits. No physical unit is invented.

The owner can express a maximum average difference and/or a
maximum individual difference in the recorded response scale,
or leave both empty and continue the discussion. Both fields begin
empty. “只记进草稿” updates only the proposed limits, rather than
starting training. “慢慢想” leaves this undecided and does not
generate a nudge. A separate confirmation would be required to
start the configured trial. The optional draft-limit CLI on the
development branch implements the corresponding review checks; this
illustration is not a working UI or a claim that conversational
understanding has been implemented.

Rendered at 720 × 1600 and visually inspected at phone proportions.
All 30 text bounding boxes fit at 360px logical width without
overlap; both fields and both action targets are 46px high.
Checked text contrast ≥5.99:1, and verified all three plotted
lengths, common baseline, mean and maximum. This is a static design
check, not a human study.

### Repeated observations are a research question, not an instruction to delete

[Chinese concrete strength discussion card](concrete-repeat-bound-desktop-zh.svg)
uses real public observations from the
[Concrete Strength development probe](../../benchmarks/active-learning/CONCRETE-REGRESSION-DEV.md)
and the read-only repeat summary. Of 1,030 records, 19 distinct input
vectors recur; nine have differing reported answers. The widest
same-input group in the pinned CSV has four records: 22.9 MPa at
data record 115 (file line 116), and 55.9 MPa at data records
107, 110 and 112 (file lines 108, 111 and 113). All eight selected
input values agree; identity of the physical specimen does not
follow. The three points at 55.9 are stacked vertically only
to make repeated observations visible, not a second numeric axis.

The graphic uses the same scale for all points and bands:
`x = 102 + 8*(MPa - 10)`. The example of a 10 MPa permitted
individual difference is explicitly hypothetical, not the user's
choice or a construction recommendation. Its two possible
prediction ranges [12.9, 32.9] and [45.9, 65.9] cannot overlap.
Even the midpoint 39.4 has maximum error 16.5 on these records,
and no other single prediction can have smaller maximum error.
This bound is for the supplied inputs on observed records, not
future error or a prediction interval.

The discussion agent asks whether missing conditions ought to be
recorded, or whether the idea should instead explore predicting
variation. The latter is a research possibility, not an implemented
training mode. The coordinator does not decide which record is
wrong, discard it, order additional experiments, or rush the owner.
The original table and numerical draft guard remain intact.

Rendered and visually inspected at 1100 × 800. All 41 text bounds
fit without overlap; three action targets are at least 49 pixels
high, and checked text contrast is at least 4.86:1. Verified
actual group and counts from the pinned CSV, all four point
positions, both tolerance-band endpoints and arithmetic. This is
a static design and no human-use acceptance result is claimed.

### A range is a choice of what to predict, not a better accuracy badge

[Chinese interval-objective mobile draft](interval-objective-mobile-zh.svg)
uses the fixed-width ExtraTrees comparison in the
[whole-mixture development experiment](../../benchmarks/active-learning/CONCRETE-INTERVAL-DEV.md).
Both methods use the same point model and requested 90% coverage.
Calibration by individual records: mean full width 19.37 MPa,
87.77% of row-visits and 83.72% of whole-mixture visits covered.
Calibration by group maximum: 24.04 MPa, 92.99% and 89.87%.
The graphic rounds observed coverage to one decimal and explicitly
keeps the missed 90% group target visible. Neither method guarantees
future group results. The 4,120 row-visits and 1,708 group-visits
come from repeated partitions of the same public data, not newly
measured specimens or verified independent batches. Both width bars
use x=40+7.4·width (MPa), with a shared zero baseline.

The question is what the scientist wants to know, not which
calibration algorithm to run. Both choices are initially unselected.
An alternative idea and a pause are separate, equally accessible
actions; recording an objective does not trigger training. Point
prediction is supported in the current local numerical workflow;
ranges are still research only. Do not surface this interaction as
a working product flow or promise a confidence guarantee.

Rendered 720 × 1800 and inspected at 360px logical width. Verified
both bars and all four coverage figures against the JSON ledger,
37 text bounds with no intersections/clipping, four action targets
at least 46px high, and text contrast at least 5.59:1 against the
paper/panel backgrounds. No human-use test or implementation.

### Forecasting begins with when the decision must be made

[Chinese mobile forecast-horizon discussion](forecast-horizon-mobile-zh.svg)
distinguishes a next-hour estimate updated when new measurements arrive
from a whole-week forecast made now. The two deliberately schematic
timelines are not to scale and contain no invented measured results.
Actual previous targets may be used in the former only when they are
available; the latter cannot access future observed targets and must
be investigated separately. Current local forecast commands support
only rolling one-step prediction with explicitly supplied history.
No week-ahead model, accuracy or future data availability is promised.

The green note is grounded in the 05:00 checkpoint's actual Bike Sharing
audit and repeatable forecast export (see
[verification log](../results/sota-week-verification-2026-12-24.md)):
17,379 recorded hours across 17,544 slots, 165 missing slots and 482
records without every requested lag, including initial history. Review
has 4,376 records, of which 4,306 are eligible. Missing values are not
zero and the audit does not prove timely arrival in actual operation.
Only eligible review records were scored; this is not a real deployment.
The choice is the user's research intent, not a choice of algorithms.
Neither option is selected; the second remains an open research
question rather than an error. Other ideas and pausing are equally
available; no action starts training or changes an existing plan.

Static design, rendered 720 × 1940 and visually inspected at 360px
logical width. All 37 text bounds fit without intersections, four
action targets at least 46px high, text contrast at least 5.25:1.
Three reported counts checked against the actual audit and report.
No interactive implementation or human-use test.

### Review an unfamiliar source before promising generalization

[Chinese text-source mobile discussion](text-source-mobile-zh.svg)
continues the idea-first workflow after a real local text model has
been exported. It uses the verified 07:30 text-classification
experiment in [text preparation](../text-preparation.md). The two
bars have a shared 280px full scale: 119/160 = 74.375% on Amazon/Yelp
validation used to select a model, and 641/996 = 64.3574% on IMDb-only
review used after selection. The green segment is correct answers,
the hatched part incorrect answers. Both sets have equal category
counts, and the 355 errors on the reserved source are explicitly
visible. This is neither a causal comparison of sources nor a
future-performance guarantee; the two sets have different roles
and sources. Do not conflate this single run with the separate
paired transfer study.

The discussion agent asks which readers the model should serve.
The user can choose the original sources, new sources, another
idea, or pause without pressure. Both choices call for new,
previously unused examples, not reuse of the scored IMDb records
as a final evaluation after tuning. Neither is preselected. The
coordinator keeps the existing trial and model available; a choice
only opens further discussion, and does not authorize additional
data collection, training, or changing the existing model. The
local text export and prediction path is real; this screen and
any next-trial interaction remain a static design, not a deployed UI.

Rendered 720 × 1990, inspected at 360px logical width. All 29 text
bounds fit without intersections, four action targets at least
46px high, conservative text contrast at least 5.09:1. Checked
the counts and both bar widths against the actual trial report.
No participant testing or interactive implementation.

### Decide what the model should observe, before choosing preprocessing

[Chinese image-view mobile discussion](image-view-mobile-zh.svg)
uses two original garment vector illustrations: an overall silhouette
and a magnified detail. These are expressly schematic, not images
from the training set, example real photos, or model output. The
discussion asks whether the person cares about whole objects or
local details, before proposing crops, resize, gray/color conversion
or a more suitable model. Neither choice is selected and the
person can share other ideas or pause. The coordinator preserves
the original material and does not begin training.

The evidence note shows the actual 09:00 bounded Fashion-MNIST
experiment: 28×28 grayscale pixels, 329/400 review examples correct,
weakest category 18/40. Verified directly against the experiment's
report. It does not conclude that fine detail caused these errors;
nor is the score evidence for full-resolution color photography.
Current local classifier supports a single small, fixed input grid,
not arbitrary photo sizes or region identification. The two
illustrations represent possible user goals, not already implemented
cropping or segmentation. This interaction remains static design.

Rendered 720×1950 and visually inspected at 360px logical width.
All 26 text bounds within the content margins and no intersections;
four action targets at least 46px high. Conservative text contrast
at least 5.99:1 against the three paper/panel backgrounds.
No human-use result or interactive implementation.

### Discuss a representation that cannot tell the answers apart

[Chinese feature-collision mobile discussion](image-feature-collision-mobile-zh.svg)
shows where the coordinator would return a paused draft to the
conversation, not to an error inbox. The two differently colored
swatches are original schematic illustrations, not the actual
synthetic images or output. The measured example is the 10:45
regression fixture in [image preparation](../image-preparation.md):
80 different RGB pixel arrays become one exact all-zero
brightness-gradient representation, despite two recorded answer
categories. Recomputed the distinct pixel and feature counts.
This is a deliberately constructed verification case, not an
estimate of how often the problem occurs on real photos.

The discussion agent asks whether color is part of the idea.
If it is, propose preserving color and review a new draft. If
not, understand why the answers differ before changing examples
or representations. Neither response is selected and neither
starts training, removes pictures, or changes the agreed plan
by itself. The user can answer in their own words or leave.
The current local command already stops on exact transformed
input collisions; it does not know what the user's intended
distinction means or guarantee that another view will work.
The coordinator should keep both original pictures and the
reason for pausing. No automatic optimization or repeated
notification.

Rendered 720×1880 and visually reviewed at 360px logical width.
25 text bounds fit without intersection, four action targets
at least 46px high, minimum text/background contrast 5.99:1.
Static design only, no interactive UI or human testing.

### Keep an unsupported idea on the research table, not in an error inbox

[Chinese two-phone exploration/board storyboard](research-only-board-storyboard-zh.svg)
uses the explicit read-only intent contract in
[the discussion guide](../intent-discussion.md). The invented
brief is preserved exactly: “从叶片照片定位每一个病斑”. The
two original leaf drawings contrast a whole-image category with
positions of individual spots, not real photos or model output.
The latter goal is not implemented by the current local image
classifier. The discussion does not replace it with the former,
promise localization, or ask for training data before agreeing
on the intended research. It offers a focused question about
what would count as the location being correct, a neutral
choice to leave it for later, and space to keep talking.

The second screen illustrates the result **if** the person
chooses to leave the new idea on the board. The coordinator
keeps the original wording apart from a finished development
example. The 68/90 correct number is the actual known-source
Beans color-distribution run recorded in
[image preparation](../image-preparation.md), with a clear
no-reliable-diagnosis limit. It is not the user's data or a
localization result. No task is silently queued, no prompt to
return at a certain time, no automatic notification.

Replayed `draft-intent` with the explicit unsupported answer
and image input, then with pause: actual states `research_only`
and `intent_paused` preserve the goal, have no route and do not
start training. The persistent board and interaction in the
storyboard are **design**, not an implemented saving mechanism
or live UI. Rendered 1488×1776, two 360px logical phone panels;
41 text bounds fit with no intersections, all five action
targets at least 44px, conservative text contrast at least
5.99:1. Visually inspected; no human participant test.

## Later experiments can behave differently · desktop

![Two checked model results on the same future-batch development records, with a quiet invitation to examine what changed.](chronological-result-desktop-zh.svg)

Actual aggregate results from the [research-only chronological
classification example](../table-time-review.md#real-research-only-development-replay)
are used, not an invented improvement: two fixed-budget proposals
(both 120 fitting, 180 validation, 294 batch-8 review) yielded 65
and 109 correct; 33.71% and 52.63% are the unweighted means of
the six per-category recalls, not correct/294. The six time markers
represent the scope of the allowed fitting history, not sample counts
or progress. The evidence remains visible, including the weak absolute
performance. The coordinator offers a discussion about different
measurements instead of automatically choosing the new model or
tuning against an already scored batch. No conclusion that time is
the cause; keep the next final evaluation separate. No pressure,
automatic action, notification or model switch. The source explicitly
restricts research use; no safety or commercialization claim.

Rendered at 1120×780, inspected visually: all text bounds in the
canvas margins, no intersecting text boxes, two action rectangles
46 px high; minimum representative text contrast 5.99:1 (muted
on sage), based on the specified colors. The still is not an implemented
comparison UI, deployed agent, or user study.

## Same model, different recording conditions · mobile

![Quiet audio research card with actual 315/450 and 86/90 review results and two unhurried choices.](audio-source-review-mobile-zh.svg)

Both cards represent the **same** 400-label FSDD model, frozen before the
[90-record AudioMNIST development review](../benchmarks/agentic/AUDIO-CROSS-CORPUS.md).
315/450 (70%) is the original-corpus held-out speaker review; 86/90
(95.56%) is three other declared recording sources in a small different
public corpus after an explicit lossy format conversion. The lowest
individual-category correct counts are 9/45 and 6/9 respectively
(not necessarily the same category). They are not two versions of the
model or a controlled before/after improvement. Use identical card and
bar styling, no winner badge or praise for the higher score; leave the
denominators and weakest class visible. The bars depict the proportion
correct, not a training progress indicator.

The coordinator invites a discussion of the intended recording
conditions. The other choice leaves the record on the research desk.
Neither starts training, changes the model, automatically promotes it,
sets a reminder, or silently edits the person's research goal. The
data and counts are public development evidence, not the user's
experiment or a broad accuracy claim. Preserve these results; use
unexamined, genuinely different recordings for a future evaluation.

Static design only. Rendered at 720×2080 from the 360×1040 logical
layout and visually reviewed. All 28 text bounds fit within horizontal
margins with no intersections; both action targets ≥44px. Minimum
representative text contrast 5.99:1. The actual aggregate counts and
weakest category supports were independently checked against the
two result reports. Not an implemented UI or a human usability test.

## Returning to an earlier idea · desktop

![Material research table with the current unconfirmed idea on the left, an unobtrusive notebook on the right, and unrelated work unchanged.](idea-return-desktop-zh.svg)

A new desktop composition for the case where a person changes their mind
and then returns to their original idea. The current proposal is the
only decision card, using the owner's own language. Past work is a
quiet notebook, not an inbox or a stack of approval requests. The
coordinator's note does not demand a response; no new trial or
notification is triggered. On a narrow layout, preserve the decision card
and unrelated work first and make the notebook an optional reading
section below them, not a tab or modal obstacle.

The material example and the unrelated unit-check task are fictional.
The local [current-revision contract](../intent-discussion.md#keep-the-coordinator-pointed-at-the-current-idea)
now supports refusing an old approval even when the draft content returns
to identical bytes. A local replay using this drawing's original goal
and explicit category → numeric → pause → category states returned
`paused`, `idea_review_needed`, and `idea_changed` for the prior
revision token. None checked the environment or started training.
The actual state file keeps only the current revision and draft
fingerprint. The notebook history, multi-project board, independent
work execution and buttons in the drawing are **design only**, not
implemented features. No scrolled history is needed to understand the
current choice. No automatic transfer of approval from the old version.

Rendered at 1120×820 with Noto CJK fonts; visually inspected.
34 text bounds inside margins, no intersections; two action rectangles
46px high (one has a 1px outline), minimum representative text
contrast 5.74:1 on the warm notebook background. A static visual
check is not responsive behavior, accessibility conformance or a user
study. The [first-look guide](first-look-zh.md) includes unprimed
questions for this view.

## A comparison is not a decision · mobile

![Two numerical models on the same 324 reviewed records; paired counts, mean and worst error, direction of bias, and a calm invitation to discuss what matters.](numeric-pair-mobile-zh.svg)

This drawing uses the [actual paired public development receipt](../results/numeric-pair-development-2026-12-24.json).
Both models had 12 acquired training answers; 324 records in 22 separate
condition groups were used for comparison. Model A is the uniform sample
with ExtraTrees, model B the representative sample with Ridge. A is closer
on 138 records and B on 186; the exact-absolute-error tie count is zero.
The bar represents those proportions (not confidence). Mean absolute error
is 4.98 versus 4.11 dB, while maximum error is 19.28 versus 19.55 dB.
Signed mean error is −1.49 versus +1.28 dB, not an uncertainty interval.
There are two changed factors, so do not infer that sampling alone caused
the difference. This is previously inspected development data, not an
independent final assessment or a claim about general model superiority.

Both choices are stylistically equal and leave the existing models intact.
Pausing does not start a reminder or create another training task. The
existing local comparison command reports these numbers but does not
recommend a model; the depicted conversation and screen are static only.
The [first-look guide](first-look-zh.md) tests understanding rather than
persuasion to continue. Rendered at 720×2040, logical width 360; actual
receipt values and bar lengths cross-checked. Text bounding boxes and
44px action heights checked, visually inspected; no responsive or human
usability test.

## The finished trial belongs on the desk · desktop

![A warm research desk with a local exported model, its 28-answer accounting, two different scopes of review, and an unhurried coordinator.](measurement-result-desktop-zh.svg)

This static composition follows the actual
[measurement review development receipt](../results/numeric-measurement-review-development-2026-12-25.json).
The representative-acquisition model used 12 fitting answers, 8 for
choosing a recipe and 8 for its first check, out of 1,179 candidate records;
the partition strip is exactly 12:8:8, not a progress indicator. These
were already recorded public answers replayed into a blank candidate
table, not measurements newly acquired by TrialPlot. There is a local
export and all the original files remain. The candidate table is not
an indication that 1,179 new answers are expected.

The right side gives the same frozen model's two distinct review scopes:
eight reserved answers (mean absolute error 3.58 dB, maximum 6.11 dB)
and 324 separate records in 22 condition groups (4.11 and 19.55 dB).
These are development data already inspected, not comparable pre/post
tests or unseen independent confirmation. A higher number on the right
is not evidence of deterioration in the model, and the observed maximum
is not a bound for future predictions. Identical visual weight avoids
either hiding the larger error or making an artificial trend.

One coordinator invites the person to discuss their own intended use
and which errors matter, while keeping the finished artifact as a
completed task rather than announcing it as something new to resolve.
There is no required choice, countdown, new collection, automatic
training or notification. For narrow layouts, preserve the exported
artifact and answer budget first, then both review scopes as adjacent
reading cards, then the coordinator note. Do not render the scopes as
separate tabs.

Rendered in Inkscape at 1120×820 with Noto CJK, visually inspected.
All 44 text bounds are inside the margin, none intersect, both action
rectangles are 46px high, and the minimum contrast across the
specified text palette and three backgrounds is 5.12:1. Counts
and rounded error numbers checked against the receipt. The local CLI
supports these data operations; the composition and actions are design
only, not deployed UI, responsive behavior or human usability evidence.

## A new measurement is not an emergency · desktop

![A warm research desk with the saved fictional paper-time model, the new-input range count, an uncommitted note, and two equally weighted next choices.](new-input-range-desktop-zh.svg)

This design focuses on the moment before predicting new records with an
already saved model. It uses the [fictional paper drying exercise](../../examples/paper-drying/README.md)
and the exact [input-range check receipt](../results/numeric-input-range-development-2026-12-25.json).
The original candidate table contains 60 records, with 28 fictional
answers filled for the finished trial. New records 4–12 are above
the original thickness maximum, while records 1–3 lie within each
column's original range; all 12 temperatures remain within range.
The 12 numbered cards are actual data-record positions, not scores,
confidence levels, or a progress bar. No raw limits or future answers
are needed for this view. The comparison covers the entire original
table, not merely the 12 acquired fitting answers: even an in-range
new record may be a combination the model has never seen.

On the board, the saved artifact remains complete, the new input
check is also complete, and a possible new idea (humidity) remains a
memo, not an assigned task. Considering a new input does not invalidate
the previous result. The coordinator suggests two choices of equal visual
weight: explicitly run the **existing** local model for a prediction
(no changes to the model), or return to exploratory discussion about
a future measurement plan (no new task until its scope is agreed).
The question is about what the person wants to learn, not a demand
for immediate attention. Leaving the desk does not start either
operation, send reminders, or transform unfinished ideas into work.

The current CLI performs the read-only range check and separate
prediction, but this board and discussion behavior remain **static
design only**. The diagram uses retrospective fictional inputs, not a
new physical experiment. Rendered 1120×820 in Inkscape using Noto CJK
and visually inspected; 49 text bounds inside margins with no text
intersections, both choices 48px high, minimum palette text contrast
4.87:1. At smaller widths stack the saved artifact, the check and then
the coordinator question; preserve the explicit counts and record
numbers instead of hiding them behind a tab. No responsive implementation,
human usability validation, or SOTA claim.

## Keep the answers already collected · desktop

![Warm desk with the retained original mixed table, proposed 28 new answers and a coordinator inviting a discussion about prior measurements.](supplemental-measurement-desktop-zh.svg)

This design is based on the historical public acoustic
[supplemental plan](../results/numeric-supplement-plan-development-2026-12-25.json)
and its [worksheet replay](../results/numeric-supplement-worksheet-development-2026-12-25.json).
The original table has 1,179 records, 25 already answered and 1,154
blank. The blank count is **not** a backlog. The hypothetical person
has discussed using previous answers only for fitting, and the proposed
new budget is 12 fitting, eight model-selection and eight final-review
answers. These are distinct purposes; the strip represents the exact
12:8:8 budget, not completion. Total proposed fitting is 37 answers.
The two new evaluation roles use distinct wholly blank groups; that
does not prove prior non-exposure or independence.

The board preserves the original data, puts the unconfirmed proposal
in discussion, and leaves the remaining records outside the task list.
The coordinator asks about prior use before commitment. Confirming the
draft requires agreement to the counts, units, old-answer fitting-only
role and suitability of the reserved new groups; it does **not** export
a worksheet or begin a measurement or fitting. Discussion remains an
equally weighted option. Leaving triggers no work, reminders or new
tasks. The separate local CLI can execute the confirmed steps and
verify the answers; this composition is an unimplemented static
design, not actual workflow state or user-tested UI.

Rendered 1,120×820 in Inkscape using Noto CJK and visually inspected:
40 text bounds within canvas margins, none intersect; both choices are
48 px high, minimum palette text contrast 5.12:1. Counts verified
against the historical receipt. At mobile widths, stack the saved
source, proposed budget, unassigned records and coordinator; preserve
the distinct labels and numbers without a progress ring or tabs.

## A public source before downloading · research table

![A quiet research table showing a confirmed idea, a real public-data candidate, a future evaluation question and two equal actions to download or discuss](public-source-research-table-zh.svg)

This full desktop composition uses a fictional raisin-variety idea and
the real [UCI Raisin source](https://doi.org/10.24432/C5660T) from the
[reviewed public-data workflow](../public-data.md). It distinguishes
900 already recorded examples, seven measured shape inputs and two
variety answers from photos (not in the source). The project board
keeps the agreed question on the left; a single coordinator owns the
candidate and any future work. The two equally styled choices do not
select anything by default. Download consent only retrieves the
reviewed source; fitting is a later separate choice. Source order,
absence of independently identified origins/cameras and local-only
handling are visible before any decision. Leaving it untouched is a
valid option, without a nudge.

At 1280×900, all 45 text bounds are inside the canvas and disjoint;
both decision targets are 48px high. Representative text contrast
is 5.94:1 or higher for the shown semantic text/background
combinations. The warm illustration is explicitly a drawing, not
a sourced or generated specimen photo. Rendered and visually
inspected; still a design proposal, no interactive UI or human
usability measurement.

## The original question stays on the table · source mismatch

![Desktop design: actual electricity bill goal stays on the board, while a relevant simulated source is explicitly not the answer](goal-preserved-source-desktop-zh.svg)

![Mobile design: the same source-versus-goal distinction with equally weighted next steps](goal-preserved-source-mobile-zh.svg)

This design addresses an observed mistake, not just an empty state:
the [six-choice local-model development check](../public-data.md#building-energy-grouped-public-simulation-demonstration)
incorrectly selected simulated heating load for an actual-bills goal
with independent measured-building validation. The fictional goal is
retained verbatim, and the real UCI source is described as 768 **simulation**
records / 12 base building shapes, not actual bills. The soft green paper
shows what is present; the terracotta paper describes what is absent in
words, not color alone. A small line illustration is explicitly not a
measured building or result. The board remains a board, not a queue of
agents asking questions.

The discussion partner identifies the difference; the responsible
partner keeps the original research question and offers one decision.
Both next-step buttons have equal visual weight and no default selection:
continue discussion about finding actual bills, or save a separate
simulated-load idea. Neither starts source acquisition or fitting.
The latter is a distinct, unconfirmed idea, not a rewritten goal or
permission to run an experiment. Leaving the board untouched is valid
without notification, deadline, or nagging. The executor receives no
training or download task from this card.

At 1280×900 and 360×924, respectively 47 and 31 text bounds fit the
canvas without overlap. Both decision choices are 54px high in both
layouts, and the quiet third action is 44px high. Representative text
contrast is at least 5.07:1 for the semantic text/background pairs
(including clay on warm paper, pine on green, and white on pine).
Both screens were rendered in Inkscape and visually inspected. Static
proposal only; no implemented interaction, user test or assessment of
training results is implied.

The following is a desired behavior contract for later implementation,
not a claim of an existing live UI. Keep the confirmed goal revision
and any optional simulated experiment distinct:

| Person's action | Original project | New idea / board | Executor |
|---|---|---|---|
| Open the possible source | Unchanged | Shows mismatch, not a solution | No task |
| Continue looking | Unchanged | One discussion about what records are needed | No download/fit authorization |
| Save a simulated idea | Unchanged | Distinct unconfirmed draft, not a new task | No task |
| Return later / dismiss | Unchanged | Card remains available, no duplicate | No task or nudge |
| Change the actual-bills goal | Only on explicit new confirmation | Old choice cannot authorize new revision | No task until separately reviewed |

Acceptance must include a coordinator seeing an incorrect model
suggestion, rather than assuming a model's source metadata proves
semantic fit. Use the [first-look interview prompts](first-look-zh.md)
with real target users before implementing or publishing interactive UI.

## From possible public titles to a rolling forecast (Chinese design)

![A quiet desktop forecasting table](rolling-forecast-desktop-zh.svg)

[Desktop name-discovery draft](semantic-discovery-desktop-zh.svg) ·
[Mobile name-discovery draft](semantic-discovery-mobile-zh.svg) ·
[Mobile forecast draft](rolling-forecast-mobile-zh.svg).

Four stills use the actual [installed local title-discovery receipt](../results/uci-semantic-selected-metadata-2026-12-25.json)
and [historical Seoul rolling audit](../results/public-forecast-seoul-development-2026-12-25.json).
Both name-discovery screens preserve exactly the authored model query
「预测共享自行车每小时的租用需求」 and its five genuine
retrieved titles in returned order, with their numeric public IDs.
Two distinct datasets happen to share the exact name Traffic Flow
Forecasting; both IDs remain visible. Nothing in the image says those
titles are appropriate, verified, or selected. No raw data or license
is inferred. The first discussion question distinguishes actual
rentals from unsuccessful attempts to rent; the example of an empty
station explains why these are different quantities without requiring
the person to know model jargon.

The forecasting screens depict a **later fictional state**, only after
the person explicitly confirms a clarified original idea, selects
a specific source and separately reviews its inputs, answer,
limitations and data preparation. This is not an automatic transition
or an assumption of consent. The quoted clarified idea is the same
on desktop and phone, and intentionally concerns observed counts.
The historical UCI source really has 8,760 hours and 295 zeros.
The time segments are from the real conditional audit: 168 earliest
hours provide context but are not eligible forecast targets for
lags 1/24/168, 5,664 eligible training hours, 1,464 validation hours
and 1,464 review hours. They sum to 8,760. The bar is proportional
to record counts, not a chart of the rental values, and not a
progress meter. The conditional numbers do not claim training
already happened. The actual experiment's MAE is deliberately absent
from this pre-confirmation stage.

### Desired handoff contract (design only)

| Person's choice | Discussion and board | Responsible partner / executor |
|---|---|---|
| Actual rentals | Record that intended answer in a new, unconfirmed clarification; keep the original exact idea and prior revision | No automatic public source selection, metadata request or training |
| Unmet rental demand | Preserve that distinct research goal; leave unrelated title leads visible but unapproved | Continue discussing the needed records; no substitution of observed counts |
| Choose a numbered public title after discussion | Show provider metadata for exactly that explicitly selected ID; clearly separate contents/license/suitability | At most an explicit metadata-only request; neither retrieval nor a title score approves data acquisition |
| Confirm a particular source and its limitations | Record reviewed inputs, exact answer and evaluation; explicit preparation is separate | May prepare only the separately confirmed source; no fit |
| Can obtain earlier actual observations | Keep the conditional past-label example tentative; discuss specific lags and chronological boundaries | Recompute eligibility for the chosen plan; no fit without separate exact draft confirmation |
| Only know time | Create a separate calendar-only forecast draft, with no past-label input; show its own counts | Recompute the audit, do not silently reuse the conditional lag example or its old confirmation |
| Defer at any step | Keep one current card on the existing project; either decision remains unselected | No new task, duplicate card, reminder, countdown or demand to answer execution agents |
| Change the idea, source, lag or boundaries | Preserve revision history and invalidate the superseded draft | Only a new exact audited confirmation can start the executor |

If earlier count records will not truly arrive before prediction,
a rolling lag plan is not appropriate. A later fixed-week request
cannot be rewritten as repeated one-hour forecasts; further
discussion is necessary. The existing executor refuses missing
exact prior-label history when a forecast requires it.

All four are static SVG designs, not a new application. At
1280×900 and 360×1078 the discovery screens contain 52 and 40 text
objects; at 1280×900 and 360×1136 the forecast screens contain 46
and 41. Inkscape measured no overlapping or off-canvas text bounds. Desktop decision cards are equal 376×78 px; both phone
decision cards are 298×54 logical px; all quieter defer controls
are 44 px high. Representative foreground/background pairs on the
ivory and green paper have minimum contrast 5.996:1. Both color
and text distinguish the timeline segments; the original idea is
not indicated only by color. The stills were rendered and visually
inspected. For later implementation, use real radio semantics,
visible keyboard focus, logical reading order, and IDs in accessible
names for duplicate titles; keep the question and its choices
together. These are acceptance intentions, not interactive
accessibility tests, user-study results or deployment approval.


The audit script `python scripts/check_rolling_design.py` checks
the exact five returned titles and IDs, duplicate-ID preservation,
the unchanged original query across devices, the chronological
counts against the actual receipt, choice geometry, contrast and
rendered text bounds. [Static design audit](../results/rolling-design-audit-2026-12-25.json)
SHA-256 `2fe08d05a14fcc2f1fe644d2de7d855676e7afb09eb76402ed8e90f2e6f2e632`. It also rejects embedded script, links or
foreign HTML; these are not implemented interfaces. The preceding
[remote CI 469](https://github.com/HEXUXIU/TrialPlot/actions/runs/51731617966)
passed both Python versions before this design-only change.

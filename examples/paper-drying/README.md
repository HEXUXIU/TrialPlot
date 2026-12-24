# 一杯咖啡的时间，试试训练自己的测量模型

> 想法：我想根据纸样的厚度和室温，估计它要晾多久。手头有 60 个待测纸样，但我不想把每个都测一遍。

这里的纸、温度、时长**全部是虚构的练习数据**。我们故意安排后面一批纸样更厚，以便看看模型遇到没见过的材料时会怎么样。没有进行实际物理实验，也不建议拿这些数值安排真实生产。

你可以让自己信任的助手照着下面的步骤做，停在每个确认点；也可以在安装 TrialPlot 的电脑上自己操作。现在的版本是终端工具，不是已经上线的咖啡馆界面。

## 1 · 先把想法说清楚

我们要的是一个分钟数，不是「干了 / 没干」分类。厚度、室温是输入；晾干所需的分钟数是答案。同一批纸样可能相似，所以批次整体分开，但批次号码不让模型当输入。

在这次练习，愿意花 28 次虚构测量：12 次用来学、8 次挑选模型、8 次留到最后检查。另假定平均误差最多 2 分钟，单次最多 5 分钟。这些是练习时事先商定的标准，不是科学上的通用阈值。

数据都在这个目录：

- [待测表](candidates.csv)：60 条，答案全部空白。
- [练习用的填写结果](pretend-measurements.csv)：稍后才用，模拟刚刚完成的 28 次测量。
- [新纸样](new-samples.csv)：12 条，用于试用模型。
- [另一批练习答案](later-review.csv)：预测后再核对，不交给训练流程。

## 2 · 让助手先挑要测的纸样

完成[安装](../../README.md#first-run)，激活环境后，在仓库的这个目录运行。以下是 macOS/Linux/WSL 的命令，需要不存在的输出目录。要重复练习，请另建一份工作目录。

```sh
cd examples/paper-drying
agentic-automl plan-numeric-measurements \
  --csv candidates.csv --target drying_minutes \
  --feature-column thickness_mm --feature-column air_temp_c \
  --group-column paper_batch --seed 17 --acquisition uniform \
  --fit-answers 12 --validation-answers 8 --review-answers 8 \
  --max-mean-absolute-error 2 --max-absolute-error 5 > plan.json
```

先看 `plan.json`：要测几个？哪些留到最后？这个阶段没有训练。真实项目里也可以讨论是否想换一种选样方式；**这个练习的预填答卷只对应以上方案**。

确认这份方案后，取得计划文件的指纹：

```sh
PLAN_SHA=$(python -c 'import hashlib; print(hashlib.sha256(open("plan.json","rb").read()).hexdigest())')
agentic-automl export-numeric-measurement-sheet \
  --candidate candidates.csv --plan plan.json \
  --confirmed-plan-sha256 "$PLAN_SHA" --output worksheet
```

打开 `worksheet/measurements.csv`，只有 28 条要测的记录和空白答案。实际项目中，填好之后另存为 CSV，保留记录号、列名和原来的测量值；不需要把其他 32 条也填上。

## 3 · 把今天测到的答案放回来

为了演示，不必真的测纸样：我们已经提供了一份填写好的虚构答卷。

```sh
agentic-automl import-numeric-measurement-sheet \
  --candidate candidates.csv --plan plan.json \
  --sheet pretend-measurements.csv --confirmed-plan-sha256 "$PLAN_SHA" \
  --output answers
```

打开 `answers/import-manifest.json`，查看 `checked_answers`。它应当显示 28 条已填、0 条待补。如果只填了部分，也可以回收保存；没有填完不会启动训练。原表与计划未改动，私有的 `answers/answered.csv` 是新副本。

## 4 · 同意开始，得到能带走的模型

你确认了方案与答卷后再运行。不要把这一步当成自动同意。

```sh
ANS_SHA=$(python -c 'import json; print(json.load(open("answers/import-manifest.json"))["checked_answers"]["answered_csv_sha256"])')
agentic-automl run-numeric-measurements \
  --candidate candidates.csv --plan plan.json --answered answers/answered.csv \
  --confirmed-plan-sha256 "$PLAN_SHA" --confirmed-answered-sha256 "$ANS_SHA" \
  --output my-model
```

打开 `my-model/report.json`，看 `selected_model`（选中的方法）、`review`（留出的 8 条误差）和 `review_acceptance`（先前约定的误差要求）。如果结果不好，模型和实验记录也会保留下来，不偷偷改方案或再讨要数据。

`my-model` 是自己的本地模型文件夹。只加载自己生成且信任的模型；Joblib 文件可以执行代码，不要随意加载陌生人的文件。

## 5 · 用没见过的纸样试一下

先看看这些纸样有没有超出最初的测量范围，再让刚才的模型预测，接着用另一批已有答案核对。这三条命令都不会重新训练。

```sh
agentic-automl check-numeric-input-range --bundle my-model --pool candidates.csv \
  --csv new-samples.csv --locate
agentic-automl predict-numeric --bundle my-model --csv new-samples.csv --trust-local-model
agentic-automl check-numeric-model --bundle my-model --pool candidates.csv \
  --csv later-review.csv --trust-local-model
```

这次虚构练习中，12 条里有 9 条超过最初的厚度范围，温度都在原范围内。其余 3 条也不代表模型就熟悉这些组合。范围检查只提供一个讨论线索，不是可信度保证。

如果后来那批效果更差，这不是「再试一个直到分数好看」的理由，而是一个值得讨论的新问题：是不是需要测一些更厚的纸样？是否还缺湿度之类的重要输入？这个练习不能告诉你真实原因。新想法应先形成新方案，再留出没用来选模型的新数据检验。

这是一次本地完整工作流练习，没有在线服务、自动数据采集或通用科研能力的承诺。更多可选项见[数值预测手册](../../docs/numerical-prediction.md)。

### 这次练习实跑的结果

在 Linux 的已安装版本（Python 3.12、scikit-learn 1.8.0）上，从仓库外重复运行两次，结果一致：12 条用于学习、8 条用于挑选、8 条用于检查。选中 ExtraTrees。留出的 8 条平均误差约 **1.75 分钟**，最大约 **3.18 分钟**，满足两个假定目标；另一批 12 条平均误差却达到 **2.72 分钟**，最大 **4.21 分钟**，12 条都低估，平均误差未达目标。不是说这种材料真有这个规律，而是示范「一次检查合格并不是以后都合格」。其他软件版本可能有差别。

[实跑记录](../../docs/results/paper-drying-installed-development-2026-12-25.json) · [已安装版本验证脚本](../../scripts/smoke_measurements.py)（含不完整答卷拒绝训练、模型重新加载和误差独立核算；不使用真实纸样、不调用网络模型）。

<details>
<summary>虚构数据的生成规则（复现用，不是物理公式）</summary>

从 0 起编号的批次 g=0…11，每批 i=0…5。厚度 t=round(0.4+0.11g+0.04i,2)，温度 u=21+2i+g%3。故意构造答案 round(20+9t−0.5(u−20)+(g%3−1)×0.8+((g+2i)%5−2)×0.3,2)。前 10 批只给输入，由固定方案挑 28 条答案；后两批作为另一批检查。输入、公式参数和门槛均为演示设计，不是独立科研证据。

</details>

# 已有一些答案？接着做自己的模型

> 我已经测过几个纸样，但还有很多空白。不想从头来，也不想把全部都测完。

这是另一份**完全虚构的练习**，不是上一次纸样模型的真实续训，也不是物理公式或实验数据。用原来 60 条虚构输入作为示例，再用人为编造的数值练习补测。你的真实项目可能需要完全不同的数量、单位与样本分组。

## 1 · 先保留已经知道的

[原混合表](mixed.csv)有 60 条输入，其中 8 条已有答案、52 条还是空白。空白不等于 52 项待办。

假设我们一起确认：旧答案可以用来帮助模型学习，但不能再用来做全新的独立检查；这次想新增 14 条，其中 6 条继续学习、4 条挑选模型、4 条选好后最后检查。两个检查分别留出没有旧答案的不同批次。实际是不是独立，还要核对以前有没有看过这些答案。

在[安装](../../README.md#first-run)好 TrialPlot 的环境后，在这个目录的一份新副本里运行以下命令。也可以请自己的助手操作，不过每次确认都应该由你决定。

```sh
agentic-automl draft-intent --language zh --goal "想接着研究纸样晾干时间" \
 --answer-kind number --input-kind table --numeric-answers supplement > idea.json
```

这只记录想法。核对想法之后，可以用下面两句让负责人检查本地环境，**不是开始测量或训练**：

```sh
IDEA_SHA=$(python -c 'import hashlib; print(hashlib.sha256(open("idea.json","rb").read()).hexdigest())')
agentic-automl prepare-handoff --intent-draft idea.json --confirmed-intent-sha256 "$IDEA_SHA" --language zh
```

## 2 · 只安排 14 条新测量

```sh
agentic-automl plan-numeric-supplement --csv mixed.csv --target drying_minutes \
 --feature-column thickness_mm --feature-column air_temp_c --group-column paper_batch \
 --seed 17 --use-existing-for-fit --fit-new-answers 6 \
 --validation-new-answers 4 --review-new-answers 4 > plan.json
```

检查计划是不是符合你的想法：8 条旧的学习用答案、14 条新请求。确认后才导出工作表：

```sh
PLAN_SHA=$(python -c 'import hashlib; print(hashlib.sha256(open("plan.json","rb").read()).hexdigest())')
agentic-automl export-numeric-supplement-sheet --original mixed.csv --plan plan.json \
 --confirmed-plan-sha256 "$PLAN_SHA" --output worksheet
```

这张小表只列要新测的记录，不包括旧答案。填好后可以另存为 CSV。如果朋友测了另一部分，可以重复传入 `--sheet` 合并；不同答案发生冲突时不会自动覆盖。

## 3 · 回收答案，再决定是否训练

这里直接使用提供的[虚构新答案](pretend-new-answers.csv)，仅对应上述固定计划：

```sh
agentic-automl import-numeric-supplement-sheet --original mixed.csv --plan plan.json \
 --confirmed-plan-sha256 "$PLAN_SHA" --sheet pretend-new-answers.csv --output answers
```

查看 `answers/import-manifest.json` 中的 `checked_answers`：8 条旧答案保持原样，14 条新答案填完。还缺时停在这里，保存记录，之后再补。确认方案及完整答卷后，才进行以下本地拟合：

```sh
ANS_SHA=$(python -c 'import json; print(json.load(open("answers/import-manifest.json"))["checked_answers"]["answered_csv_sha256"])')
agentic-automl run-numeric-supplement --original mixed.csv --plan plan.json \
 --answered answers/answered.csv --confirmed-plan-sha256 "$PLAN_SHA" \
 --confirmed-answered-sha256 "$ANS_SHA" --output my-model
```

模型学习使用 14 条（8 旧 + 6 新），另有 4 条挑选、4 条最后检查。原表未改变。只加载自己生成并信任的模型；Joblib 文件可能执行代码。

## 4 · 对另一批纸样试用

用[另一批虚构输入](new-samples.csv)预测，再用[编造的参考答案](later-review.csv)核对。完整原混合表用于检查两批记录是否重叠，不要用新答卷替代。

```sh
agentic-automl predict-numeric --bundle my-model --csv new-samples.csv --trust-local-model
agentic-automl check-numeric-model --bundle my-model --pool mixed.csv \
 --csv later-review.csv --trust-local-model
```

观察模型在四条计划检查记录和十二条其他记录上的误差，但不要把虚构数据的准确度当作真实科学结果，也不要把这两批记录的误差当成一次“优化前后”比较。如果结果不适合自己的想法，回到讨论桌继续探索即可。

[已安装版本验证脚本](../../scripts/smoke_supplement.py)会专门验证不完整答卷、过期确认、合并与独立误差核算。它使用脚本中的模拟确认，并不代替你的真实同意；不是互动产品或自动采集实验。

### 练习数据与实跑记录

为了便于复现，所有答案都是用同一个人为设定的简单数值规则制造的：
`18 + 8 × 厚度 − 0.28 × (室温 − 20) + 0.6 × (批次编号除以 3 的余数)`，
保留两位小数。这不是纸的实际干燥规律。1–8 号原记录作为已有答案，其他待补记录由固定计划选出。另一批输入来自两个不同的虚构批次，只在训练后核对。

在已安装的 Linux 版本上，两个独立回放选中 Ridge；四条计划检查的平均偏离约 **0.156 分钟**、最大约 **0.178 分钟**，另十二条的平均偏离约 **0.568 分钟**、最大约 **0.954 分钟**。这些只是程序运转的验证；为了练习而人为设计的简单规律不能用来证明现实中的能力。模型、清单、记录位置、报告和预测均可重复，旧数据不变。

[实跑记录](../../docs/results/paper-supplement-installed-development-2026-12-25.json)

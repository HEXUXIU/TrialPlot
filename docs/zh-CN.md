# TrialPlot｜试田

**下一批，哪几条样本最值得标？** TrialPlot 把“随机挑”“挑不确定的”和“挑模型在验证集上容易判错的类别”放到同样的预算下比较。它交付训练好的分类器，也保留切分索引和测试报告，让别人能复查这个决定。

## 第一次来，挑一条路

- **不拿自己的数据，先做一个能带走的模型。** [用虚构包裹从草稿走到模型](first-parcel-zh.md)。先看草稿，再训练，最后用两件新包裹试一下。
- **想试有文字也有数字的表。** [美术教室的小试验](../examples/art-materials/README.md)用材质和折痕数做判断，也能看出哪些记录有没见过的类别。
- **想做一个小科研测量项目。** [纸样晾干时间练习](../examples/paper-drying/README.md)从 60 条待测记录中拟定 28 次虚构测量，回收答卷、训练、带走模型，再试一批没见过的纸样。已有部分答案时，可以看[补测练习](../examples/paper-supplement/README.md)：保留旧值、只安排新测量、回收合并后再决定是否训练。
- **有想法但还没有数据。** [一起看看可核对的公开数据候选](public-data.md)：可选的本地模型根据原始想法建议一个已核对的候选，也可以不选；它可能判断错误。确认来源、答案和局限以后才下载，不会自动开始训练。[逐步审查资料](public-data.md#guided-source-discussion-keep-the-original-idea)会保留原始想法，分别确认输入、答案和验证要求；不匹配就继续讨论其他来源。 也可以[在本地查公开 UCI 资料名称目录](public-discovery.md)，不把研究想法发给资料站；候选仅供进一步核对。
- **只想看看「研究桌」长什么样。** [五张设计稿](design/first-look-zh.md)可以直接看，不用装东西。图上的按钮不能操作。

现在能跑的是本地终端里的实验工具，不是上线的对话工作台。没网的电脑可参考[离线安装](offline-wheel-transfer.md)。

如果想法还没有说清，先[讨论什么样的答案有用](intent-discussion.md)。只记录待确认的意图，不猜目标，也不自动训练。

### 这个开发分支目前可以练习什么？

- 用表格数据判断类别，或比较下一批最值得标的例子（下文）。
- [预测一个数值](numerical-prediction.md)，例如单个连续测量值。
- [预测下一次观测](forecast-preparation.md)，先提供规定间隔的历史记录；不等于预测任意长的未来。
- [判断一段文字属于哪一类](text-preparation.md)，明确来源与答案后，用小规模本地模型。
- [判断一张图片属于哪一类](image-preparation.md)，先明确要观察什么。已有[真实叶片照片实验](results/beans-square-development-2026-12-24.md)，也保留失败与取舍，不能用于可靠病害诊断。
- [探索录音分类](audio-preparation.md)：可以检查本地文件、标签和来源，讨论标注数量、生成方案并确认后试训导出，也可以携带本地模型做预测，并用明确不同录音来源的已标注样本复核。

这些都是有边界的本地工作流：先确认方案、拟合、保留模型与复核记录，再对新例子试用。主动标注模拟集中在原表格分类流程；数值测量另支持先拟定有边界的方案、再填写和核对真实或练习答案后训练。其他流程使用已有答案。还没有完整的自主采集、训练任意模型或上线的 VibeML 界面，也没有证明 SOTA。

## 安装并试跑

从仓库根目录运行（macOS、Linux 或 WSL，Python 3.10+）：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m agentic_automl run --goal "Recognize handwritten digits" --budget 200 --batch-size 50 --output runs/digits
```

若要使用图片流程，请在同一环境安装 `.venv/bin/python -m pip install ".[images]"`。目前仅支持有安全目录访问能力的 POSIX 环境。

Windows 用户见 [PowerShell 配置](../skills/trialplot-onboarding/SKILL.md#set-up)。克隆和安装通常需联网；不需要注册账号。

打开 `runs/digits/report.json` 看结果；同目录的 `model.joblib` 可用于预测，`split.npz` 保存切分索引；`model-manifest.json` 记录预测命令、输入列的顺序和实际使用的软件版本。分享前，请检查列名和报告里的目标描述。输出目录必须是新的。安装依赖后，此例不需网络或 API Key。

不确定答案在哪一列？先运行 `.venv/bin/python -m agentic_automl check-csv --csv train.csv --header-only`，只在本地查看有效表头的列名和顺序，不读取数据记录。列名也可能敏感。

带自己的 CSV 时，先运行 `.venv/bin/python -m agentic_automl check-csv --csv train.csv --target category`。把 `category` 换成你要预测的列名。检查不会训练或写文件，会给出可用的训练标签预算范围；通过检查不代表数据一定能回答你的问题。

报告中的 `held_out_baseline` 把模型和「总猜训练样本里最常见的答案」放到同一批未见样本上比较。两者打平或模型更差时，高准确率也不能说明模型有用；单次胜出也不够。

如果项目在开跑前就定好了最低分，例如每一类同样重要、平衡准确率至少 90%，可在 `run` 后加 `--min-balanced-accuracy 0.90`。报告会写明是否达到；没达到也会保留模型和报告。这个门槛不参与调参，也不是部署许可。

如果同一个人、设备或试样有多行数据，在预检和训练都加 `--group-column specimen_id`，把列名换成你的分组列，并保持同一个 `--seed`。同组数据不会跨训练、验证和测试；模型不读组号。无法安全划分时会停止，不会悄悄改回按行切分。

**结果不是“主动挑数据总是赢”。** 在同一 ExtraTrees 学习器、同样切分的 5 个配对种子上，digits 的平均平衡准确率从随机的 93.52% 升到 critic 的 94.60%；wine 则是随机 98.97%，高于 critic 的 98.49%。digits 花了 200 个训练标签，另用了 360 个验证标签；wine 是 75 + 36。这些是已有标签池上的模拟，不是从零采集标注，更不是全领域 SOTA。

[全部 30 次运行](../benchmarks/active-learning/CLI-BENCHMARK.md) · [自带 CSV 和预测指令](../README.md#bring-your-own-data) · [设计与下一步](product-positioning.md)

本地 CSV 也可以显式指定类别列：在检查和训练命令后都加 `--categorical-column 列名`（最多四列，可重复指定）。编码只从用于拟合的训练记录学习；遇到没见过的类别仍可预测，但不代表对它可靠。导出模型可能保留训练中见过的类别值。

### 实验发生在不同时间？

如果希望模型能用于下一批实验，先[核对按时间保留的样本](table-time-review.md)，不要随意打乱。这个本地工具检查你确认的批次顺序、答类覆盖和重复记录，也能以相同样本数量拟定使用早期全部批次或最近批次的两种草案；草案不会开始训练。用户确认后可使用独立的本地按时间分类命令，不会自动改变原有普通表格流程。

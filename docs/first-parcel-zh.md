# 第一次试田：做一个能带走的模型

先用虚构包裹试一次，不用交自己的文件，也不需要账号、GPU 或联网
推理。这次只做一件事：根据包裹的长度和宽度，判断它走普通通道还是
超尺寸通道。

如果还没装好，看[安装说明](../README.md#first-run)。下面的 `python` 要指向
已装好 TrialPlot 的虚拟环境。可以在仓库根目录跑；没有仓库也可以按下面的方法跑。
`runs/first-parcels` 应当还不存在；已做过一次就换个新目录。

### 没网、没有源码，也可以先试虚构包裹

在有网的电脑上准备[离线安装包](offline-wheel-transfer.md)，另存这页和两张示例表：
[`training.csv`](../examples/parcel-routing/training.csv)、
[`unlabeled.csv`](../examples/parcel-routing/unlabeled.csv)。
保存 CSV 原文件，不要存成网页。离线电脑装好后，在新目录里建
`examples/parcel-routing/`，把两张表放进去，回到这个新目录执行下面的三段命令。
如果还没启用虚拟环境，把每段开头的 `python` 换成离线安装时创建的
`.venv/bin/python` 的完整路径。中间那段会自动沿用同一个 Python。

不用复制源码、安装缓存或自己的数据。仅在 Linux x86-64、Python 3.12
和兼容离线安装包上验证过；不是跨系统安装或模型兼容保证。

## 先看草稿，不训练

```sh
python -I -m agentic_automl draft-csv \
  --goal "把普通包裹和超尺寸包裹分开" \
  --csv examples/parcel-routing/training.csv --target route \
  --budget 16 --output runs/first-parcels > parcel-draft.json
```

打开 `parcel-draft.json`。这是刚保存的草稿，不是训练结果。示例共有
32 条带答案的记录：16 条给模型学，7 条用来选做法，7 条留到最后检查；
还有 2 条没用到。这里不会请你补标，也没有生成模型。
如果先不做，留着草稿就行。

## 同意这个草稿，再运行

下面只执行你刚在本机生成并看过的草稿，不要拿别人给的草稿来运行。
如果表格变了，或者留给训练、选做法、最后检查的记录换了，这轮不会开始。
即使每一组的条数没变，里面也可能是不同的记录。遇到这种情况，用当前
环境重新做一份草稿，看过再跑，不要跳过检查。

草稿记的是确认时的完整文件位置。换终端目录不改变输出位置；如果
移动了表格或想换输出目录，请重新做草稿。分组没变也不保证换环境后
得到同一个模型。

```sh
python -I - <<'PY'
import json
from pathlib import Path
import subprocess
import sys

draft = json.loads(Path("parcel-draft.json").read_text(encoding="utf-8"))
subprocess.run([sys.executable, "-I", "-m", "agentic_automl",
                *draft["run_arguments"]], check=True)
PY
```

如果用 Ctrl+C 中断，草稿仍在，也不会自动重跑。先看看输出目录是否
已经有完整结果，再决定要不要换个新目录重试。
内存不足时也不会自动重跑：准备草稿时出错表示没有开始训练；
已开始试验时，先核对输出目录，不要把报错当成「没有保存结果」。

打开 `runs/first-parcels/report.json` 看那 7 条最终例子的结果。
其中 `existing_answer_use` 把用到的已有答案分开记：16 条训练、7 条
挑选方案、7 条最后检查。本次没有向您索要新标注；这不代表之前没人
花时间标过，也不代表程序可以从未标注的表中选出同一批例子。
### 打开报告，先看这两行

- `test` 是关着答案直到最后才查的那批：这次跑出的模型答对 7 件，共 7 件。
- `held_out_baseline` 是用**同一批**包裹做的简单对照：每次都猜同一个常见答案，这次对了 3 件。训练里两种答案一样多，程序按固定顺序猜大件；如果一律猜普通件，会对 4 件。

因此这次不是「只靠一个常见答案就拿高分」。但只查了 7 件，不代表新包裹也
一定判得对。报告里的 `accuracy` 是这批答对的比例；两类分别答对多少，
看 `test.per_class`。里面的 `support` 是检查了几件，`missed` 是其中
判成其他类的件数。对照做法在 `held_out_baseline.per_class` 有同一批的
对应数字。两类都没漏，不等于边界处也没问题。

## 用另外两件包裹试一下

```sh
python -I -m agentic_automl predict \
  --model runs/first-parcels/model.joblib \
  --csv examples/parcel-routing/unlabeled.csv --trust-local-model
```

示例输出按新表顺序：`standard`（普通）和 `oversize`（超尺寸）。
这是模型给的两个答案，不是另外两次准确率测试。这条命令只加载你刚
做的模型，不重新训练。想带去另一台兼容的电脑，
把 `model.joblib` 和 `model-manifest.json` 一起带走；原训练表不用跟着
拷。只加载你自己生成并信任的模型。用自己的数据时，分享前先检查
报告、草稿和清单中的目标或列名，也别把模型本身当成不含私人信息。

要换成自己的点子，不必从调参数开始。先说清楚「什么时候要做这个
判断」和「什么样的答错会给你添麻烦」，再决定用哪些表列和例子。
[完整样例与核对办法](../examples/parcel-routing/README.md)

如果提示某条记录「从第几行开始」，去原 CSV 的对应文本行查找。
带引号的一格可以跨好几行，所以这个行号不是表格软件显示的第几条记录。
报错不附那条记录的内容。

核对新表时，列名和顺序以导出的说明为准。列名前后的空格也算列名的一部分，
不用为了通过核对而把列名里的空格去掉。

如果交接检查提示模型和清单对不上，它会先停下，不读待预测的新表。
从原来的导出目录取回成套的模型和清单，再重新核对。

### 七件都判对，也可以再找几个难例

比如先约定一条虚构规则：长加宽达到 40 厘米就走大件通道。它跟原表的
32 条已有答案都一致，但原表离分界线较远。链接里的固定配置实跑，预留的
7 件都对，另查靠近分界的 8 件却只对了 4 件。这里不是在估算实际错误率，
只是说明该去哪找模型
可能判断不准的例子。如果业务本来就有这样一条清楚的规则，直接用规则。
[难例表与复跑步骤](../examples/parcel-routing/README.md#a-perfect-small-result-can-miss-the-decision-boundary)

如果自己的表不只填数字，可以接着试
[美术教室的中文示例](../examples/art-materials/README.md)：一列文字材质、
一列折痕数，以及一种训练表里没见过的新材质。

### 想和最简单的做法比一比？

拿到另外一批、已经有答案的包裹，可以用导出模型核对。这一步不重训。
如果你原本的做法是“都先当作普通件”，在**看这批答案之前**定下对照：

```sh
agentic-automl check-model --model runs/first-parcels/model.joblib \
  --csv later.csv --target route --trust-local-model --baseline-label standard
```

这里的路径和列名换成自己的。核对用的表包含模型原来需要的输入列，
再加一列已有答案。对照只会回答 `standard`，不从新表里挑最占便宜的答案。
报告分别数两边都对、只模型对、只固定答案对、两边都错。
不要用同一批既选对照又宣称它通过了独立检查。

如果草稿说两条输入相同、但答案或样本分组不同，按提示的**记录号**回查。
表头不算第 1 条；一格里换了行，仍是同一条记录。工具不会替你挑一个答案，
也不会在报错里打印原始输入、答案或分组名。

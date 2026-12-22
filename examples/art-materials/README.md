# 不只有数字：美术教室的小试验

这是一份虚构的旧材料清单。你想先看看，能不能根据「材质」和
「折痕数」判断一件材料要不要整理。材质不是数字：不用自己给纸板、
布料和细绳编数字，直接告诉试田「材质」是一列类别。
真实项目中，先和实际使用这些材料的人确定什么叫「可直接用」。

从仓库根目录开始。用已安装 TrialPlot 的 Python，选一个尚不存在的
输出目录。先看看草稿，这一步不会训练。

```sh
python -m agentic_automl draft-csv \
  --csv examples/art-materials/training.csv --target 处理方式 \
  --categorical-column 材质 --goal '看看旧材料要不要先整理' \
  --budget 12 --output runs/art-first > art-draft.json
```

打开自己刚生成的 `art-draft.json`。`input_columns` 按顺序列出模型要用的两栏：
「材质」「折痕数」。
`input_fields` 还会列出读法：材质是类别（`category`），折痕数是数字（`number`）。
先确认读法合适、作决定时就能拿到这两栏；没出现提示也不代表验证过。
改了模型要看的栏位，或把一栏从数字改作类别，先生成并查看新草稿，
不要直接改旧草稿的启动指令。
混合表里遇到无效的数字或类别时，会提示原表的列号与这条记录的起始行，
不复述单元格内容。
这张表已有 24 条答案：12 条给模型学，
5 条挑做法，5 条最后查，另外 2 条没用。只运行自己刚生成并审核过的草稿。

```sh
python - <<'PYTHON'
import json
from pathlib import Path
import subprocess
import sys

draft = json.loads(Path("art-draft.json").read_text(encoding="utf-8"))
subprocess.run([sys.executable, "-m", "agentic_automl",
                *draft["run_arguments"]], check=True)
PYTHON
```

新表只保留「材质」和「折痕数」，顺序与模型清单一致。只加载自己生成且信任的模型。

```sh
python -m agentic_automl predict --model runs/art-first/model.joblib \
  --csv examples/art-materials/new.csv --trust-local-model
```

你会收到两条预测。给上面的命令加上 `--locate-unseen-categories`，
可同时看到 `category_check`：这份新表的第 2 条（不算表头），在
「材质」列里用了模型拟合时没见过的值。报告只列列名和记录号，
不复述材质；如果无法核对拟合过的类别，报告会写
`vocabulary_unavailable`，意思是没法确认，而不是全都见过。

第二条软木仍能得到一个答案，**但能给答案不等于测准了**。把这种材料留给人工判断，或单独
准备有答案的软木样例再核对。预测不会偷偷学习新材质。这份小表仅供
练习，不是美术教室的使用建议。分享模型前也要留意：训练中见过的
类别名称可能保存在模型里。

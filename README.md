# KKBox 音乐复听预测

**Section 6 · Recommendation System**　[项目说明 PDF](项目说明.pdf) ｜ [赛题与数据](https://www.kaggle.com/competitions/kkbox-music-recommendation-challenge/data) ｜ [已评分预测](results/submission.csv) ｜ [成绩记录](results/score.json)

给定听众、歌曲和播放入口，预测该听众是否会在一个月内再次播放这首歌。每条测试记录只输出一个概率。比赛用 ROC AUC 评价排序。已提交文件的赛后成绩为 **Public 0.79164，Private 0.79010**。测试集真实标签由 Kaggle 保管，本地可核对文件及历史留出段成绩。

## 快速检查

在本目录打开 PowerShell。已有 Python 3.11 或更高版本时，可直接执行以下命令。它只用标准库，逐行比对 2,556,790 个 ID、检查顺序、唯一性及概率范围，并核对已评分 CSV 的 SHA-256。

```powershell
python -B run.py
```

本机也可以直接执行 `uv run --offline --no-project --python 3.12 python -B run.py`。下方的快速评估需要先装好特征环境。

## 安装与执行

实测使用 Python 3.12 做特征与评估，Python 3.11、PyTorch 2.5.0+cu124、NumPy 2.1.0 做神经网络计算。下方示例用 uv 创建两个环境，适用于支持 CUDA 12.4 的 NVIDIA 设备。每条运行命令均可独立执行。初次安装依赖需要网络，数据与权重已包含在本地项目中。

```powershell
uv venv .venv --python 3.12
uv venv .venv-torch --python 3.11
$py = ".\.venv\Scripts\python.exe"
$net = ".\.venv-torch\Scripts\python.exe"
uv pip install --python $py -r requirements.txt
uv pip install --python $net -r requirements-torch.txt --index https://download.pytorch.org/whl/cu124
& $py -B -m unittest discover -s src -p "test*.py" -v
```

已有兼容环境时，直接把 `$py` 和 `$net` 设为相应 Python 可执行文件的路径。只有 CPU 时可将网络环境的安装命令换成 `uv pip install --python $net numpy==2.1.0 torch==2.5.0 --index https://download.pytorch.org/whl/cpu`。代码自动选设备，CPU 运行耗时较长，未在 CPU 上进行全量验证。

| 目标 | PowerShell 命令 |
|---|---|
| 直接用保存的预测和原始标签复算末段 AUC，无需 GPU | `& $py -B evaluate.py` |
| 直接复算开发段 AUC | `& $py -B evaluate.py --split development` |
| 从原表加载权重，生成测试集预测 | `& $py -B run.py --mode replay --torch-python $net` |
| 加载留出段权重，检查末段 AUC | `& $py -B run.py --mode replay --split validation --torch-python $net` |
| 复算开发段 | `& $py -B run.py --mode replay --split development --torch-python $net` |
| 从头训练并评估末段 | `& $py -B run.py --mode train --split validation --torch-python $net` |
| 从头训练并生成比赛预测 | `& $py -B run.py --mode train --torch-python $net` |

`evaluate.py` 读取 `data/train.csv` 最后一列标签与 `results/` 中按原行序保存的概率，检查 AUC 和对数损失。该操作不训练模型，也不改动任何文件。

`run.py` 的训练与重放默认写入 `runs/模式_数据段/`，例如 `runs/replay_test/`。目录非空时用 `--out ./runs/replay_02` 指定新目录。每次都从原表构建特征，会产生数 GB 至数十 GB 中间文件。建议测试集重放前预留 12 GB，全量重训预留 35 GB。内存有限时可加 `--workers 2` 降低片段检索并行度。原始运行设备为 6 GB 显存的 RTX 3060 Laptop。

- 测试模式输出 `submission.csv` 和 `metrics.json`。重放时 `identical_to_reference` 表示能否逐字节复现已评分文件。跨设备、浮点库或重新训练可能产生差异。
- 留出段输出 `probabilities.npy` 和 `metrics.json`，后者记录 ROC AUC 和对数损失。代码只写本地文件，不会上传。
- 训练与推理采用同一网络的三个随机种子。每个种子对两个窗口起点的概率取均值，再平均三个种子的逐行概率。不能直接将三个 AUC 求平均。

## 数据与验证

`data/` 内含原始解压 CSV。train.csv 有标签，test.csv 仅有待预测行和 id。members.csv 提供会员字段，songs.csv 提供歌手、曲风、语种和时长，song_extra_info.csv 提供用于解析国家和年份的 ISRC。原始行序影响分块、检索和类别编码，请保留。更换数据目录时传入 `--data 路径`。原始数据仅随这份本地工作副本保存，分享项目时请按赛事规则处理数据。

将训练表按原行序切成五块。块 1 建立历史，块 2 起每块只读取此前块标签来生成历史统计。下表按自然序号表示，权重文件中的数字采用从零起算的待预测块编号，5 代表官方测试表。

| 数据段 | 拟合记录 | 评估记录 | ROC AUC | 权重文件 |
|---|---:|---:|---:|---|
| 开发段，第 4 块 | 2,950,967 | 1,475,484 | 0.779086 | memory_3_*.pt |
| 末段，第 5 块 | 4,426,451 | 1,475,484 | 0.784206 | memory_4_*.pt |
| 官方测试表 | 5,901,935 | 2,556,790 | Private 0.79010 | memory_5_*.pt |

末段已用于多次探索，分数用于本地回测。整批前后无标签记录可以参与构建上下文。原表没有精确时间，行距仅近似表示间隔，无法保证标签在真实播放时已经成熟。该模型用于批量比赛预测，实时服务需要重新设计可见范围。

## 代码导读

| 位置 | 功能 |
|---|---|
| run.py | 组织特征构建、模型训练或重放、评估及导出 |
| src/prepare.py、features.py、taste.py | 编码实体，计算历史复听率、入口校正及个人口味 |
| src/geometry.py、listening_context.py、transitions.py、returns.py | 捕捉协同相似度、活跃节奏、相邻变化与歌手回访 |
| src/cooccurrence.py、cross_run.py、order.py | 统计局部和跨段共听关系及方向 |
| src/playlist.py、gap.py | 多曲模板对齐，比较经过目标曲和直接跳过的路径 |
| src/encoding.py、matrix.py、sequence.py | 标准化与量化、组成 608 列输入、按听众分窗 |
| src/retrieve.py、pool.py | 检索同一人的其他片段，生成 16 维关系和 64 维摘要 |
| src/attention.py、network.py | 局部序列、窗口注意力、跨段记忆读取和训练循环 |
| src/test_retrieval.py、check_submission.py | 片段边界与方向测试、提交格式校验 |
| schema/、weights/、results/ | 字段顺序、三组权重、参考预测和实测指标 |

### 一条记录如何得到分数

听众先听了 B，另一个片段出现 A、C。其他听众的播放顺序可支持 A 到 B 及 B 到 C 这两条邻接关系。模型还检查 A 到 C 的直接路径，避免把相邻歌曲自动解释成缺失的播放。每条记录检索前后各至多两个片段，排除本段。在 48 首歌窗口中，双向 GRU 和四头注意力给出局部分数。用窗口表示查询两头记忆注意力，门控决定修正幅度。无有效片段时修正为零。最终对局部分数与修正量之和应用 sigmoid。

训练每轮变换窗口边界，五轮依次偏移 0、24、12、36、0 条。随机种子为 2041、2042、2043。批量为 192 个窗口，优化器 AdamW，权重衰减 0.015，OneCycleLR 峰值学习率 0.003，损失为忽略补齐位置的二元交叉熵。详见 [网络实现](src/network.py)。



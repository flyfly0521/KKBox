# KKBox 复听预测

预测听众首次播放一首歌后，一个月内是否会再次播放（Kaggle KKBox 音乐推荐挑战赛）。评价指标为 ROC AUC。

## 结果

| 预测 | 本地验证 AUC | Private | Public |
|---|---:|---:|---:|
| 基线 | 0.784206 | 0.79010 | 0.79164 |
| 第一层修正 | 0.785200 | 0.79030 | 0.79199 |
| 最终模型 | **0.785504** | **0.79065** | **0.79240** |

线上成绩为赛后提交，见 [截图](results/kaggle_score.png)。最终提交文件为 [results/submission.csv](results/submission.csv)，共 2,556,790 行。

验证段是训练表最后 1,475,484 行。开发中多次用它选择分支和修正强度，因此本地结果不是盲测。

## 目录

```
main.py               命令行入口
kkbox/
  config.py           路径和数据常量
  utils.py            文件工具
  data/               原始数据编码、歌曲信息、缓存读取
  features/           特征
    session.py          会员状态、听歌节奏、听众习惯
    playlist.py         歌单共现
    feedback.py         对相似歌曲的历史反馈
    affinity.py         跨播放片段的歌曲关联
    routine.py          相似时段的行为与活跃度
    credits.py          歌手、词曲作者、歌名、发行关联
    sequence.py         播放片段切分（公用）
  models/             LightGBM 修正模型
    correction.py       两层公用的训练与融合函数
    stage1.py           第一层，5 个分支
    stage2.py           第二层，7 个分支
  evaluation/         指标、验证报告、提交文件检查
models/               基线概率、两层已训练的模型和融合权重
results/              提交文件、验证预测、评估指标、成绩截图
tests/                单元测试
data/raw/             原始比赛数据（需自行放入）
```

## 方法

1. 训练数据按原顺序等分为五块。第四块训练修正模型，第五块用于验证；特征只使用目标块之前的标签。
2. 第一层在基线的对数几率上叠加 5 个分支的修正。
3. 第二层保留第一层修正的 85%，再叠加 7 个新分支。
4. 每个分支按听众做四折交叉训练，融合权重由折外预测拟合，限制在 0 到 1 之间。

部分特征会用到同一批数据中较晚的无标签播放记录，只适用于离线比赛。

## 运行

使用 Python 3.12。检查提交文件只需标准库：

```bash
python main.py check
```

其余命令需要先安装依赖，并把 `train.csv`、`test.csv`、`songs.csv`、`members.csv` 和 `song_extra_info.csv` 放入 `data/raw/`：

```bash
python -m pip install -r requirements.txt
python main.py score                             # 重新计算验证指标
python main.py replay                            # 用已保存的模型重算预测并核对
python main.py train --stage 1 --out runs/stage1 # 重新训练第一层
python main.py train --stage 2 --out runs/stage2 # 重新训练第二层
python -m unittest discover -s tests -t .        # 单元测试
```

第二层始终使用 `models/stage1/` 中的第一层模型。基线以保存的概率形式提供，不含其训练代码。

# Flappy Bird Q-Learning Final Project

浙江大学人工智能课程大作业：使用表格型 Q-Learning 训练 Flappy Bird 智能体。

最终模型在统一的 100 局连续测试中取得：

| 指标 | 结果 |
|---|---:|
| 平均分 | **663.73** |
| 中位数 | 436 |
| 标准差 | 818.16 |
| 最低分 | 7 |
| 最高分 | 6514 |

最终提交模型为根目录下的 [`q_best.pkl`](q_best.pkl)，其内容与
[`QValues/q_663.pkl`](QValues/q_663.pkl) 完全一致。

## 项目结构

```text
.
├── q_best.pkl                    # 最终提交模型
├── QValues/
│   ├── q_396.pkl                 # 平均 396.41 的里程碑模型
│   ├── q_547.pkl                 # 平均 547.46 的里程碑模型
│   └── q_663.pkl                 # 最终平均 663.73 的模型
├── src/
│   ├── q_learning.py             # Q-Learning、状态处理、训练与评估
│   ├── train_ai_or_play.py       # 主训练/测试入口
│   ├── human_play.py             # 人工试玩
│   ├── parameter_sweep.py        # 参数扫描与绘图
│   ├── state_sweep.py            # 状态定义消融实验
│   └── training_outputs/         # 训练曲线 CSV 与图片
├── experiment_results/           # 参数扫描数据、图表与模型
├── state_results/                # 状态定义实验结果
└── report/
    ├── main.tex                  # LaTeX 报告
    ├── main.pdf                  # 编译后的报告
    └── assets/                   # 报告图表和原始 CSV
```

## 环境安装

推荐使用 Python 3.12。Python 3.14 下的部分 Pygame 构建可能缺少 PNG
支持。

```bash
cd "/Users/nullstarfish/Desktop/AI Course/final-project-2026"

/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install \
  numpy matplotlib gymnasium pygame flappy-bird-gymnasium
```

运行脚本前应看到终端提示符中出现 `(.venv)`。

## 运行最终模型

```bash
cd src
python3 train_ai_or_play.py
```

程序默认读取：

```text
../q_best.pkl
```

并关闭探索，连续测试 100 局。

## 训练 Q-Table

训练参数定义在 [`src/train_ai_or_play.py`](src/train_ai_or_play.py)：

```python
alpha = 0.3
gamma = 0.90
epsilon = 0.1
iteration = 40000
```

开始训练：

```bash
cd src
python3 train_ai_or_play.py --train
```

训练时每隔 500 局：

1. 记录最近 500 个带探索训练回合的平均分；
2. 暂停训练并关闭 epsilon；
3. 使用 20 个固定测试 seed 评估当前贪心策略；
4. 恢复随机状态并继续训练。

输出位于：

```text
src/training_outputs/training_curve.csv
src/training_outputs/training_curve.png
```

中途评估会保存并恢复 Python 与 NumPy 的随机状态，因此不会改变后续训练
轨迹。

## 状态定义

环境必须显式关闭 LIDAR：

```python
gymnasium.make(
    "FlappyBird-v0",
    use_lidar=False,
    normalize_obs=True,
)
```

连续 12 维 observation 被压缩为三维离散状态：

```text
(
    到最近管道的水平距离,
    到最近下方管道的垂直距离,
    小鸟垂直速度,
)
```

三个变量乘以 `obs_mul_factor=30` 后取整，作为 Q-table 的 key。

实验表明，直接加入旋转角、上下边界和下一根管道会扩大状态组合并造成经验
稀疏，在相同训练预算下反而降低性能。

## 参数扫描

运行完整单因素参数实验：

```bash
cd src
python3 parameter_sweep.py
```

扫描参数：

- `alpha`
- `gamma`
- `epsilon`
- `obs_mul_factor`
- 死亡奖励

输出位于 `experiment_results/`：

```text
experiment_results.csv
evaluation_scores.csv
training_curves.csv
parameter_comparison.png
obs_mul_factor.png
training_curve.png
q_best_scan.pkl
```

快速检查流程：

```bash
python3 parameter_sweep.py --smoke
```

## 状态定义实验

```bash
cd src
python3 state_sweep.py --quick
```

候选状态包括：

- 原始三维状态
- 缺口中心三维状态
- 上下边界四维状态
- 加旋转角状态
- 加下一根管道状态
- 七维丰富状态

结果保存到 `state_results/`。

## 人工试玩

```bash
cd src
python3 human_play.py
```

使用空格键或方向键上键控制 flap。

## 编译报告

本机安装 Tectonic 后：

```bash
cd report
tectonic main.tex
```

生成：

```text
report/main.pdf
```

提交前请在报告标题页补充姓名和学号。

## 主要结论

1. 三维状态已经足以描述 Flappy Bird 的关键决策信息。
2. 未访问状态中两个动作 Q 值相等时应随机打破并列；固定 flap 会造成严重
   动作偏置。
3. `obs_mul_factor` 太小会产生状态混叠，太大会造成经验稀疏；30 是较合理
   的折中。
4. 死亡奖励必须足够大，才能压过逐帧存活奖励并向更早状态传播碰撞风险。
5. 相同超参数可能因训练 seed 和随机调用顺序产生巨大性能差异，因此应保留并
   复测多个模型。
6. 最终 Q-table 在 100 局测试中达到 663.73 平均分，明显超过作业文档约
   32.2 分的 baseline。


# BlackJack 强化学习实验说明

## 项目说明

本项目基于原始 `BlackJack` 框架，新增了一个不修改原有框架文件的强化学习实验模块。实验实现了 `Monte Carlo Control`、`Q-learning` 和 `SARSA` 三种表格型算法，用于学习 21 点玩家策略，并与框架中的 `ClassicalStrategy` 进行对比。

当前状态定义为：

```python
(player_points, usable_ace, dealer_upcard, stage, high_card_bin)
```

其中 `high_card_bin` 来自剩余牌靴中高牌 `10/J/Q/K/A` 比例的离散分桶，用于引入简单计牌信息。

## 运行方式

训练全部算法：

```bash
python rl/train.py --algo all --episodes 100000 --seed 42
```

单独训练：

```bash
python rl/train.py --algo mc
python rl/train.py --algo qlearning
python rl/train.py --algo sarsa
```

评估并生成报告：

```bash
python rl/evaluate.py --rounds 10000 --seed 42
```

编译课程报告：

```bash
xelatex -interaction=nonstopmode RL_Course_Report.tex
```

## 文件结构

```text
BlackJack/
├── blackjack.py
├── demo.py
├── rl/
│   ├── state.py
│   ├── mc.py
│   ├── qlearning.py
│   ├── sarsa.py
│   ├── rl_player.py
│   ├── train.py
│   ├── evaluate.py
│   └── report_generator.py
├── mc_qtable.pkl
├── qlearning_qtable.pkl
├── sarsa_qtable.pkl
├── reward_curve.png
├── results.csv
├── report.md
├── RL_Course_Report.tex
└── experiment.md
```

## 主要实验结果

在 `100000` 局训练、`10000` 局评估下，平均收益如下：

| 策略 | 平均收益 |
| --- | ---: |
| ClassicalStrategy | 1.51 |
| MC Player | -10.865 |
| Q-learning Player | -5.48 |
| SARSA Player | -5.47 |

补充观察：

- `Q-learning` 相比旧四维状态版本有小幅提升。
- `SARSA` 与 `Q-learning` 表现接近，略优 `0.01`。
- `MC` 在加入新状态后表现下降较明显。

## 结论

加入简单的剩余牌信息后，时序差分方法表现有所改善，但三种强化学习策略仍未超过 `ClassicalStrategy`。当前主要瓶颈在于状态扩展后样本被摊薄、计牌特征离散较粗，以及表格法在高噪声收益下仍需要更多训练样本。

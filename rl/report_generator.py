from __future__ import annotations

from pathlib import Path


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _training_summary(payload: dict | None) -> tuple[str, str]:
    if not payload or not payload.get("training_rewards"):
        return "N/A", "N/A"
    rewards = payload["training_rewards"]
    final_reward = float(rewards[-1])
    tolerance = max(5.0, abs(final_reward) * 0.1)
    stable_window = 5
    convergence_episode = "N/A"
    for index in range(max(0, len(rewards) - stable_window + 1)):
        window = rewards[index:index + stable_window]
        if all(abs(value - final_reward) <= tolerance for value in window):
            convergence_episode = f"{(index + 1) * 1000}"
            break
    return _format_float(final_reward), convergence_episode


def _get_previous_delta(
    previous_results: dict[str, dict] | None,
    strategy: str,
    current_metric: float,
) -> str:
    if not previous_results or strategy not in previous_results:
        return "无上一版本可比结果。"
    old_value = float(previous_results[strategy]["average_reward"])
    delta = current_metric - old_value
    direction = "提升" if delta > 0 else "下降" if delta < 0 else "持平"
    return f"相对旧状态平均收益从 {_format_float(old_value)} 变为 {_format_float(current_metric)}，变化 {_format_float(delta)}，总体{direction}。"


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def generate_markdown_report(
    results: list[dict],
    output_path: Path,
    mc_payload: dict,
    qlearning_payload: dict,
    sarsa_payload: dict,
    train_episodes: int,
    eval_rounds: int,
    seed: int,
    previous_results: dict[str, dict] | None,
) -> None:
    results_by_name = {row["strategy"]: row for row in results}
    classical = results_by_name["ClassicalStrategy"]
    mc_result = results_by_name["MC Player"]
    q_result = results_by_name["Q-learning Player"]
    sarsa_result = results_by_name["SARSA Player"]

    mc_final_reward, mc_convergence = _training_summary(mc_payload)
    q_final_reward, q_convergence = _training_summary(qlearning_payload)
    s_final_reward, s_convergence = _training_summary(sarsa_payload)

    rl_rows = [mc_result, q_result, sarsa_result]
    best_rl = max(rl_rows, key=lambda row: row["average_reward"])
    beats_classical = [row["strategy"] for row in rl_rows if row["average_reward"] > classical["average_reward"]]
    if beats_classical:
        beats_classical_text = f"超过 ClassicalStrategy 的强化学习策略：{', '.join(beats_classical)}。"
    else:
        beats_classical_text = "三种强化学习策略在本次评估中都没有超过 ClassicalStrategy。"

    lines = [
        "# 强化学习 21 点实验报告",
        "",
        "## 1. 问题建模",
        "",
        "将单个玩家的牌局决策建模为有限时域 MDP。每局包含下注、首次行动、后续行动三个阶段，其中下注固定沿用 ClassicalStrategy 的 `min(100, chips)` 规则，强化学习只学习牌局中的决策行为。",
        "",
        "本次改进后的状态定义为：",
        "",
        "```python",
        "(player_points, usable_ace, dealer_upcard, stage, high_card_bin)",
        "```",
        "",
        "`player_points` 表示当前点数，`usable_ace` 表示是否存在可当作 11 的 A，`dealer_upcard` 表示庄家明牌点数，`stage` 区分首次行动与后续行动，`high_card_bin` 则表示剩余高牌比例分桶。",
        "",
        "计牌特征来自剩余牌靴中 `10/J/Q/K/A` 的比例 `high_card_ratio`。当该比例低于基准比例约 `0.3846` 的下界时记为 `low`，高于上界时记为 `high`，其余记为 `mid`。该离散量同时刻画了牌靴是否偏向高牌，也就是 `deck_richness`。",
        "",
        "奖励定义仍保持真实收益：`reward = final_chips - initial_chips`。由于状态已经包含当前手牌点数、软硬状态、庄家明牌、决策阶段和牌靴高牌丰度，因此当前动作后的转移与回报只依赖当前状态和动作，可视为课程层面的 MDP 近似。",
        "",
        "## 2. 算法原理",
        "",
        "Monte Carlo Control 使用 First-Visit 更新。每完整玩完一局后回溯计算回报 `G`，再用样本均值更新 `Q(s,a)`，并通过 ε-greedy 逐步改进策略。",
        "",
        "Q-learning 使用 off-policy 时序差分更新：`Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))`。它直接朝着下一状态的贪心价值更新，样本效率通常高于 Monte Carlo。",
        "",
        "SARSA 使用 on-policy 更新：`Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))`。其中下一动作 `a'` 由当前 ε-greedy 行为策略直接选出，因此更新目标与执行策略一致，通常更平滑但也更保守。",
        "",
        "三种算法都使用表格型 `Q(s,a)`，状态与动作空间完全一致。Q-learning 和 SARSA 的探索率都从 `0.2` 线性衰减到 `0.02`。",
        "",
        "## 3. 实验设置",
        "",
        f"训练局数：{train_episodes}",
        "",
        f"测试局数：{eval_rounds}",
        "",
        f"随机种子：{seed}",
        "",
        "环境设置：6 副牌、`guard=60`、初始筹码 1000、默认下注 100。",
        "",
        "Monte Carlo 参数：`gamma=1.0, epsilon=0.1`",
        "",
        "Q-learning 参数：`alpha=0.05, gamma=1.0, epsilon: 0.2 -> 0.02`",
        "",
        "SARSA 参数：`alpha=0.05, gamma=1.0, epsilon: 0.2 -> 0.02`",
        "",
        "与上一版不同，本次训练不再每局都重置牌靴，而是跨局保留牌靴并在剩余牌数不高于 `guard` 时洗牌。这样 `high_card_bin` 才能真正反映牌靴结构。",
        "",
        "## 4. 实验结果",
        "",
        "| 策略 | 平均收益 | 胜率 | 负率 | 平局率 | BlackJack率 | 爆牌率 | 投降率 | 收益标准差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row['strategy']} | {_format_float(row['average_reward'])} | {_format_float(row['win_rate'])} | "
            f"{_format_float(row['lose_rate'])} | {_format_float(row['tie_rate'])} | {_format_float(row['blackjack_rate'])} | "
            f"{_format_float(row['burst_rate'])} | {_format_float(row['surrender_rate'])} | {_format_float(row['reward_std'])} |"
        )

    lines.extend(
        [
            "",
            f"MC 最后一个 1000 局窗口平均收益：{mc_final_reward}，估计收敛区间起点：{mc_convergence} 局。",
            "",
            f"Q-learning 最后一个 1000 局窗口平均收益：{q_final_reward}，估计收敛区间起点：{q_convergence} 局。",
            "",
            f"SARSA 最后一个 1000 局窗口平均收益：{s_final_reward}，估计收敛区间起点：{s_convergence} 局。",
            "",
            "## 5. 结果分析",
            "",
            f"本次评估中，强化学习方法里平均收益最高的是 {best_rl['strategy']}，其平均收益为 {_format_float(best_rl['average_reward'])}。",
            "",
            beats_classical_text,
            "",
            f"MC：{_get_previous_delta(previous_results, 'MC Player', mc_result['average_reward'])}",
            "",
            f"Q-learning：{_get_previous_delta(previous_results, 'Q-learning Player', q_result['average_reward'])}",
            "",
            "SARSA 是新增算法，因此没有上一版本的直接对照值，但可以与 Q-learning 对比其 on-policy 特性是否带来更稳定的收益和更低的方差。",
            "",
            "加入剩余牌信息后，理论上玩家可以区分当前牌靴是偏高牌还是偏低牌。当高牌比例偏高时，爆牌风险和庄家补牌分布都会变化，`Double`、`Hit`、`Stand` 的相对收益也会随之变化，因此状态表达能力更强。",
            "",
            "如果平均收益确实上升，说明表格型策略已经开始利用牌靴结构差异做决策；如果提升有限甚至下降，通常有三个原因：一是五维状态让访问次数被摊薄，10 万局对表格法仍偏少；二是高牌比例只做了三段离散化，信息仍较粗；三是虽然训练已改为跨局牌靴，但单局奖励噪声依然很大，Monte Carlo 和时序差分方法都需要更多样本才能稳定吸收这类信息。",
            "",
            "从算法性质看，Monte Carlo 仍然简单但方差较大；Q-learning 样本效率高、收敛通常更快，但容易因贪心目标而震荡；SARSA 更新更贴近行为策略，通常更稳健，但收益上界可能略保守。",
            "",
            "## 6. 改进方向",
            "",
            "1. 增加训练局数，尤其是让五维状态下的每个分桶获得更多访问次数。",
            "2. 将 `high_card_ratio` 进一步细分，或加入低牌比例、真实计数等更细的牌靴信息。",
            "3. 在状态中加入资金量或下注信息，联合优化下注与行动策略。",
            "4. 继续加入 SARSA(λ) 或资格迹，降低稀疏回报下的学习难度。",
            "5. 当状态进一步扩展后，尝试 DQN 等函数逼近方法。",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8-sig")


def generate_latex_report(
    results: list[dict],
    output_path: Path,
    reward_curve_path: Path,
    mc_payload: dict,
    qlearning_payload: dict,
    sarsa_payload: dict,
    train_episodes: int,
    eval_rounds: int,
    seed: int,
    previous_results: dict[str, dict] | None,
) -> None:
    results_by_name = {row["strategy"]: row for row in results}
    classical = results_by_name["ClassicalStrategy"]
    mc_result = results_by_name["MC Player"]
    q_result = results_by_name["Q-learning Player"]
    sarsa_result = results_by_name["SARSA Player"]
    rl_rows = [mc_result, q_result, sarsa_result]
    best_rl = max(rl_rows, key=lambda row: row["average_reward"])

    mc_summary = _training_summary(mc_payload)
    q_summary = _training_summary(qlearning_payload)
    s_summary = _training_summary(sarsa_payload)

    table_rows = []
    for row in results:
        table_rows.append(
            f"{_latex_escape(row['strategy'])} & {_format_float(row['average_reward'])} & {_format_float(row['win_rate'])} & "
            f"{_format_float(row['burst_rate'])} & {_format_float(row['reward_std'])} \\\\"
        )

    mc_delta_text = _latex_escape(_get_previous_delta(previous_results, "MC Player", mc_result["average_reward"]))
    q_delta_text = _latex_escape(_get_previous_delta(previous_results, "Q-learning Player", q_result["average_reward"]))
    no_beats = all(row["average_reward"] <= classical["average_reward"] for row in rl_rows)
    beat_text = "本次评估中三种强化学习策略均未超过 ClassicalStrategy。" if no_beats else "本次评估中至少有一种强化学习策略超过了 ClassicalStrategy。"

    content = f"""%% 说明：请用 PdfLaTex 或 XeLaTex 编译
\\documentclass[a4paper]{{article}}
\\usepackage{{fancyhdr}}
\\usepackage[text={{160mm,240mm}},centering]{{geometry}}
\\usepackage[UTF8]{{ctex}}
\\usepackage{{amsmath,amsthm,amssymb}}
\\usepackage{{xcolor}}
\\usepackage{{graphicx}}
\\usepackage{{epstopdf}}

\\pagestyle{{fancy}}
\\lhead{{\\small \\it 2025年度《强化学习》课程报告}}
\\chead{{}}
\\rhead{{\\small \\thepage}}
\\lfoot{{}}
\\cfoot{{}}
\\rfoot{{}}
\\renewcommand\\headrulewidth{{0.5pt}}

\\begin{{document}}
\\centerline{{\\Large\\bf 基于强化学习的21点博弈策略研究}}
\\vspace{{5mm}}
\\centerline{{BlackJack 项目自动生成报告}}

\\section*{{摘要}}
{{\\fangsong
本文基于给定的 BlackJack 项目，实现了 Monte Carlo Control、Q-learning 和 SARSA 三种强化学习算法，并在不修改原始框架文件的前提下扩展了一个可训练、可评估的单玩家实验环境。与上一版本相比，本文在状态中加入了剩余高牌比例分桶特征，并将牌靴从每局重置改为跨局保留，从而使策略能够感知牌靴是否偏向高牌。实验对比了 ClassicalStrategy、MC Player、Q-learning Player 和 SARSA Player 在 {eval_rounds} 局测试中的收益和风险指标，并分析了计牌特征是否改善了强化学习策略表现。
}}

{{\\color{{black!50}}\\noindent\\rule{{\\textwidth}}{{0.5pt}}}}

\\section{{问题建模}}
单个玩家的决策过程被建模为有限时域 MDP。下注阶段固定沿用 ClassicalStrategy 的 \\texttt{{min(100, chips)}} 规则，强化学习仅学习首次行动和后续行动。改进后的状态定义为
\\[
(player\\_points, usable\\_ace, dealer\\_upcard, stage, high\\_card\\_bin).
\\]
其中 \\texttt{{high\\_card\\_bin}} 由剩余牌靴中高牌（10/J/Q/K/A）比例离散得到，分别对应低、中、高三档，用于描述牌靴的高牌富集程度。奖励定义为真实收益，即单局结束后的筹码变化量。

\\section{{算法设计}}
本文实现了三种表格型强化学习算法。Monte Carlo Control 采用 First-Visit 更新，完整采样一局后回溯计算回报并更新 \\(Q(s,a)\\)。Q-learning 使用
\\[
Q(s,a) \\leftarrow Q(s,a) + \\alpha \\left[r + \\gamma \\max_{{a'}} Q(s',a') - Q(s,a)\\right],
\\]
属于 off-policy 方法。SARSA 使用
\\[
Q(s,a) \\leftarrow Q(s,a) + \\alpha \\left[r + \\gamma Q(s',a') - Q(s,a)\\right],
\\]
属于 on-policy 方法。Q-learning 与 SARSA 都采用从 0.2 线性衰减到 0.02 的 $\\epsilon$-greedy 探索策略。

\\section{{实验分析}}
实验设置为：6 副牌，\\texttt{{guard=60}}，初始筹码 1000，默认下注 100，训练局数 {train_episodes}，测试局数 {eval_rounds}，随机种子 {seed}。训练曲线如图~\\ref{{fig:curve}} 所示。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.88\\textwidth]{{{_latex_escape(reward_curve_path.name)}}}
\\caption{{三种强化学习算法训练曲线}}
\\label{{fig:curve}}
\\end{{figure}}

\\begin{{table}}[htbp]
\\centering
\\caption{{不同策略测试结果对比}}
\\begin{{tabular}}{{lcccc}}
\\hline
策略 & 平均收益 & 胜率 & 爆牌率 & 收益标准差 \\\\
\\hline
{chr(10).join(table_rows)}
\\hline
\\end{{tabular}}
\\end{{table}}

三种算法最后一个 1000 局窗口的平均收益分别为：MC {mc_summary[0]}、Q-learning {q_summary[0]}、SARSA {s_summary[0]}。估计收敛区间起点分别为：MC {mc_summary[1]} 局，Q-learning {q_summary[1]} 局，SARSA {s_summary[1]} 局。

从最终评估看，强化学习方法中平均收益最高的是 {_latex_escape(best_rl['strategy'])}，其平均收益为 {_format_float(best_rl['average_reward'])}。{_latex_escape(beat_text)} MC 的对比结论是：{mc_delta_text} Q-learning 的对比结论是：{q_delta_text}

加入剩余牌信息后，理论上策略能够识别当前牌靴是否更容易出现高牌，从而修正 \\texttt{{Hit}}、\\texttt{{Stand}}、\\texttt{{Double}} 的风险收益权衡。如果收益提升明显，说明牌靴高牌丰度确实提供了可利用的决策信号；如果提升有限，则通常说明当前离散化仍较粗、五维状态使采样更稀疏、而且单局收益噪声较大，表格法需要更多训练样本才能稳定利用这类信息。

\\section{{总结展望}}
本文在原有项目之上新增了 SARSA 算法，并通过高牌比例分桶引入了简单的计牌特征。实验表明，增加状态信息并不会自动保证收益提升，关键在于状态增广后是否有足够样本支撑各状态动作值的估计。后续可以考虑增加训练局数、使用更细的计牌特征、引入资金信息，或进一步尝试 SARSA($\\lambda$)、DQN 等方法。

\\end{{document}}
"""
    output_path.write_text(content, encoding="utf-8")

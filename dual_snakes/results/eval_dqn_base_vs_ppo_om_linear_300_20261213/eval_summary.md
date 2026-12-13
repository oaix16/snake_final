# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_base, ppo_om
- eval seconds: 154.22

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_base | 300 | 66 | 218 | 16 | 22.0% | [17.7%, 27.0%] | 20.2 | 5.91 |
| ppo_om | 300 | 218 | 66 | 16 | 72.7% | [67.4%, 77.4%] | 51.6 | 6.85 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_base | ppo_om |
|---|---:|---:|
| dqn_base | — | 22.0% (n=300) |
| ppo_om | 72.7% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_base | ppo_om | 300 | 66 | 218 | 16 | 22.0% | [17.7%, 27.0%] | 72.7% | [67.4%, 77.4%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_base | 23.0% | 26.0% | 17.0% | 22.0% ± 4.6% | [10.6%, 33.4%] |
| ppo_om | 72.0% | 69.0% | 77.0% | 72.7% ± 4.0% | [62.6%, 82.7%] |

## 长度与胜率

- dqn_base: length ↔ win 相关 0.141; length ↔ steps 相关 0.587
- ppo_om: length ↔ win 相关 0.504; length ↔ steps 相关 0.781

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

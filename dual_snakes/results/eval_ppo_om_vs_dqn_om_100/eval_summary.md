# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, dqn_om
- eval seconds: 156.55

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 100 | 70 | 29 | 1 | 70.0% | [60.4%, 78.1%] | 94.8 | 11.33 |
| dqn_om | 100 | 29 | 70 | 1 | 29.0% | [21.0%, 38.5%] | 56.4 | 9.56 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | dqn_om |
|---|---:|---:|
| ppo_om | — | 70.0% (n=100) |
| dqn_om | 29.0% (n=100) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | dqn_om | 100 | 70 | 29 | 1 | 70.0% | [60.4%, 78.1%] | 29.0% | [21.0%, 38.5%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 70.0% | 70.0% ± 0.0% | [70.0%, 70.0%] |
| dqn_om | 29.0% | 29.0% ± 0.0% | [29.0%, 29.0%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.238; length ↔ steps 相关 0.904
- dqn_om: length ↔ win 相关 0.143; length ↔ steps 相关 0.804

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

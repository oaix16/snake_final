# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: ppo_base, ppo_om
- eval seconds: 390.27

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_base | 300 | 138 | 148 | 14 | 46.0% | [40.4%, 51.7%] | 62.3 | 9.24 |
| ppo_om | 300 | 148 | 138 | 14 | 49.3% | [43.7%, 55.0%] | 65.2 | 9.28 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_base | ppo_om |
|---|---:|---:|
| ppo_base | — | 46.0% (n=300) |
| ppo_om | 49.3% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_base | ppo_om | 300 | 138 | 148 | 14 | 46.0% | [40.4%, 51.7%] | 49.3% | [43.7%, 55.0%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| ppo_base | 46.0% | 41.0% | 51.0% | 46.0% ± 5.0% | [33.6%, 58.4%] |
| ppo_om | 52.0% | 56.0% | 40.0% | 49.3% ± 8.3% | [28.6%, 70.0%] |

## 长度与胜率

- ppo_base: length ↔ win 相关 0.284; length ↔ steps 相关 0.854
- ppo_om: length ↔ win 相关 0.252; length ↔ steps 相关 0.844

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

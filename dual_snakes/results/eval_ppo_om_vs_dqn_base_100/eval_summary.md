# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, dqn_base
- eval seconds: 56.87

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 100 | 72 | 23 | 5 | 72.0% | [62.5%, 79.9%] | 52.8 | 6.99 |
| dqn_base | 100 | 23 | 72 | 5 | 23.0% | [15.8%, 32.2%] | 20.8 | 6.11 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | dqn_base |
|---|---:|---:|
| ppo_om | — | 72.0% (n=100) |
| dqn_base | 23.0% (n=100) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | dqn_base | 100 | 72 | 23 | 5 | 72.0% | [62.5%, 79.9%] | 23.0% | [15.8%, 32.2%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 72.0% | 72.0% ± 0.0% | [72.0%, 72.0%] |
| dqn_base | 23.0% | 23.0% ± 0.0% | [23.0%, 23.0%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.515; length ↔ steps 相关 0.804
- dqn_base: length ↔ win 相关 0.048; length ↔ steps 相关 0.678

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

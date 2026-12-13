# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, ppo_base
- eval seconds: 77.28

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 100 | 43 | 55 | 2 | 43.0% | [33.7%, 52.8%] | 37.9 | 7.09 |
| ppo_base | 100 | 55 | 43 | 2 | 55.0% | [45.2%, 64.4%] | 52.3 | 7.14 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | ppo_base |
|---|---:|---:|
| ppo_om | — | 43.0% (n=100) |
| ppo_base | 55.0% (n=100) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | ppo_base | 100 | 43 | 55 | 2 | 43.0% | [33.7%, 52.8%] | 55.0% | [45.2%, 64.4%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 43.0% | 43.0% ± 0.0% | [43.0%, 43.0%] |
| ppo_base | 55.0% | 55.0% ± 0.0% | [55.0%, 55.0%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.183; length ↔ steps 相关 0.834
- ppo_base: length ↔ win 相关 0.335; length ↔ steps 相关 0.770

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 679.90096037, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 2740.7458653569997, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 100, 'total_steps': 204800, 'seconds': 2405.287693513, 'seed': 2026}

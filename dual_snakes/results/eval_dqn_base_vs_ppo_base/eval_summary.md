# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_base, ppo_base
- eval seconds: 152.95

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_base | 300 | 76 | 213 | 11 | 25.3% | [20.7%, 30.5%] | 26.2 | 6.05 |
| ppo_base | 300 | 213 | 76 | 11 | 71.0% | [65.6%, 75.8%] | 65.2 | 8.17 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_base | ppo_base |
|---|---:|---:|
| dqn_base | — | 25.3% (n=300) |
| ppo_base | 71.0% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_base | ppo_base | 300 | 76 | 213 | 11 | 25.3% | [20.7%, 30.5%] | 71.0% | [65.6%, 75.8%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_base | 32.0% | 25.0% | 19.0% | 25.3% ± 6.5% | [9.2%, 41.5%] |
| ppo_base | 66.0% | 69.0% | 78.0% | 71.0% ± 6.2% | [55.5%, 86.5%] |

## 长度与胜率

- dqn_base: length ↔ win 相关 0.265; length ↔ steps 相关 0.373
- ppo_base: length ↔ win 相关 0.450; length ↔ steps 相关 0.782

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 679.90096037, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 2740.7458653569997, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 8287.963924644002, 'seed': 2026}

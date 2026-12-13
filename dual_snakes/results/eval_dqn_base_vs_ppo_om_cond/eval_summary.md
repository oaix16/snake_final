# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_base, ppo_om
- eval seconds: 188.85

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_base | 300 | 67 | 216 | 17 | 22.3% | [18.0%, 27.4%] | 24.5 | 5.87 |
| ppo_om | 300 | 216 | 67 | 17 | 72.0% | [66.7%, 76.8%] | 65.3 | 8.22 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_base | ppo_om |
|---|---:|---:|
| dqn_base | — | 22.3% (n=300) |
| ppo_om | 72.0% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_base | ppo_om | 300 | 67 | 216 | 17 | 22.3% | [18.0%, 27.4%] | 72.0% | [66.7%, 76.8%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_base | 18.0% | 27.0% | 22.0% | 22.3% ± 4.5% | [11.1%, 33.5%] |
| ppo_om | 78.0% | 68.0% | 70.0% | 72.0% ± 5.3% | [58.9%, 85.1%] |

## 长度与胜率

- dqn_base: length ↔ win 相关 0.111; length ↔ steps 相关 0.452
- ppo_om: length ↔ win 相关 0.477; length ↔ steps 相关 0.833

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 679.90096037, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 2740.7458653569997, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

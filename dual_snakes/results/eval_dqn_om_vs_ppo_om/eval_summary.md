# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_om, ppo_om
- eval seconds: 455.36

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_om | 300 | 143 | 150 | 7 | 47.7% | [42.1%, 53.3%] | 81.3 | 10.09 |
| ppo_om | 300 | 150 | 143 | 7 | 50.0% | [44.4%, 55.6%] | 92.1 | 12.07 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_om | ppo_om |
|---|---:|---:|
| dqn_om | — | 47.7% (n=300) |
| ppo_om | 50.0% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_om | ppo_om | 300 | 143 | 150 | 7 | 47.7% | [42.1%, 53.3%] | 50.0% | [44.4%, 55.6%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_om | 48.0% | 51.0% | 44.0% | 47.7% ± 3.5% | [38.9%, 56.4%] |
| ppo_om | 47.0% | 49.0% | 54.0% | 50.0% ± 3.6% | [41.0%, 59.0%] |

## 长度与胜率

- dqn_om: length ↔ win 相关 0.203; length ↔ steps 相关 0.817
- ppo_om: length ↔ win 相关 0.238; length ↔ steps 相关 0.880

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 679.90096037, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 2740.7458653569997, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 8287.963924644002, 'seed': 2026}

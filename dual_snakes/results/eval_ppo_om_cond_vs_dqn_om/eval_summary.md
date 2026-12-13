# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: ppo_om, dqn_om
- eval seconds: 494.08

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 300 | 171 | 116 | 13 | 57.0% | [51.3%, 62.5%] | 100.6 | 12.40 |
| dqn_om | 300 | 116 | 171 | 13 | 38.7% | [33.3%, 44.3%] | 74.1 | 9.98 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | dqn_om |
|---|---:|---:|
| ppo_om | — | 57.0% (n=300) |
| dqn_om | 38.7% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | dqn_om | 300 | 171 | 116 | 13 | 57.0% | [51.3%, 62.5%] | 38.7% | [33.3%, 44.3%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| ppo_om | 56.0% | 55.0% | 60.0% | 57.0% ± 2.6% | [50.4%, 63.6%] |
| dqn_om | 41.0% | 40.0% | 35.0% | 38.7% ± 3.2% | [30.7%, 46.7%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.302; length ↔ steps 相关 0.898
- dqn_om: length ↔ win 相关 0.101; length ↔ steps 相关 0.844

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 679.90096037, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 2740.7458653569997, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

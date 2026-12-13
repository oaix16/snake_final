# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_om, ppo_om
- eval seconds: 456.31

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_om | 300 | 94 | 202 | 4 | 31.3% | [26.3%, 36.8%] | 59.5 | 9.32 |
| ppo_om | 300 | 202 | 94 | 4 | 67.3% | [61.8%, 72.4%] | 100.2 | 11.62 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_om | ppo_om |
|---|---:|---:|
| dqn_om | — | 31.3% (n=300) |
| ppo_om | 67.3% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_om | ppo_om | 300 | 94 | 202 | 4 | 31.3% | [26.3%, 36.8%] | 67.3% | [61.8%, 72.4%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_om | 29.0% | 27.0% | 38.0% | 31.3% ± 5.9% | [16.8%, 45.9%] |
| ppo_om | 70.0% | 71.0% | 61.0% | 67.3% ± 5.5% | [53.7%, 81.0%] |

## 长度与胜率

- dqn_om: length ↔ win 相关 0.181; length ↔ steps 相关 0.793
- ppo_om: length ↔ win 相关 0.238; length ↔ steps 相关 0.877

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

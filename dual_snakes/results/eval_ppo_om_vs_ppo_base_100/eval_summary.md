# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, ppo_base
- eval seconds: 134.19

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 100 | 52 | 46 | 2 | 52.0% | [42.3%, 61.5%] | 64.3 | 9.42 |
| ppo_base | 100 | 46 | 52 | 2 | 46.0% | [36.6%, 55.7%] | 62.2 | 9.17 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | ppo_base |
|---|---:|---:|
| ppo_om | — | 52.0% (n=100) |
| ppo_base | 46.0% (n=100) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | ppo_base | 100 | 52 | 46 | 2 | 52.0% | [42.3%, 61.5%] | 46.0% | [36.6%, 55.7%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 52.0% | 52.0% ± 0.0% | [52.0%, 52.0%] |
| ppo_base | 46.0% | 46.0% ± 0.0% | [46.0%, 46.0%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.215; length ↔ steps 相关 0.867
- ppo_base: length ↔ win 相关 0.246; length ↔ steps 相关 0.882

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

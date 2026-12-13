# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, ppo_om, heuristic
- eval seconds: 371.40

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 300 | 193 | 97 | 10 | 64.3% | [58.8%, 69.5%] | 79.8 | 10.19 |
| heuristic | 200 | 97 | 93 | 10 | 48.5% | [41.7%, 55.4%] | 81.4 | 11.52 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | ppo_om | heuristic |
|---|---:|---:|---:|
| ppo_om | — | — | 46.5% (n=200) |
| ppo_om | — | — | 46.5% (n=200) |
| heuristic | 48.5% (n=200) | 48.5% (n=200) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | ppo_om | 100 | 100 | 100 | 0 | 100.0% | [96.3%, 100.0%] | 100.0% | [96.3%, 100.0%] |
| ppo_om | heuristic | 200 | 93 | 97 | 10 | 46.5% | [39.7%, 53.4%] | 48.5% | [41.7%, 55.4%] |
| ppo_om | heuristic | 200 | 93 | 97 | 10 | 46.5% | [39.7%, 53.4%] | 48.5% | [41.7%, 55.4%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 64.3% | 64.3% ± 0.0% | [64.3%, 64.3%] |
| heuristic | 48.5% | 48.5% ± 0.0% | [48.5%, 48.5%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.138; length ↔ steps 相关 0.887
- heuristic: length ↔ win 相关 0.147; length ↔ steps 相关 0.912

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10965.17481615, 'seed': 2026}

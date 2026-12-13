# 双蛇 round-robin 评估

- eval seeds: [4321, 4322, 4323]
- games per pair: 100
- policies: dqn_base, dqn_om, ppo_base, ppo_om
- eval seconds: 1470.19

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| dqn_base | 900 | 317 | 564 | 19 | 35.2% | [32.2%, 38.4%] | 25.7 | 6.59 |
| dqn_om | 900 | 535 | 347 | 18 | 59.4% | [56.2%, 62.6%] | 61.2 | 8.60 |
| ppo_base | 900 | 669 | 207 | 24 | 74.3% | [71.4%, 77.1%] | 87.7 | 10.22 |
| ppo_om | 900 | 241 | 644 | 15 | 26.8% | [24.0%, 29.8%] | 31.6 | 5.44 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | dqn_base | dqn_om | ppo_base | ppo_om |
|---|---:|---:|---:|---:|
| dqn_base | — | 28.3% (n=300) | 23.3% (n=300) | 54.0% (n=300) |
| dqn_om | 69.7% (n=300) | — | 32.7% (n=300) | 76.0% (n=300) |
| ppo_base | 74.0% (n=300) | 64.3% (n=300) | — | 84.7% (n=300) |
| ppo_om | 44.3% (n=300) | 23.0% (n=300) | 13.0% (n=300) | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| dqn_base | dqn_om | 300 | 85 | 209 | 6 | 28.3% | [23.5%, 33.7%] | 69.7% | [64.2%, 74.6%] |
| dqn_base | ppo_base | 300 | 70 | 222 | 8 | 23.3% | [18.9%, 28.4%] | 74.0% | [68.8%, 78.6%] |
| dqn_base | ppo_om | 300 | 162 | 133 | 5 | 54.0% | [48.3%, 59.6%] | 44.3% | [38.8%, 50.0%] |
| dqn_om | ppo_base | 300 | 98 | 193 | 9 | 32.7% | [27.6%, 38.2%] | 64.3% | [58.8%, 69.5%] |
| dqn_om | ppo_om | 300 | 228 | 69 | 3 | 76.0% | [70.9%, 80.5%] | 23.0% | [18.6%, 28.1%] |
| ppo_base | ppo_om | 300 | 254 | 39 | 7 | 84.7% | [80.2%, 88.3%] | 13.0% | [9.7%, 17.3%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | 4322 | 4323 | mean ± std | 95% CI |
|---|---:|---:|---:|---|---|
| dqn_base | 37.3% | 35.3% | 33.0% | 35.2% ± 2.2% | [29.8%, 40.6%] |
| dqn_om | 60.7% | 56.3% | 61.3% | 59.4% ± 2.7% | [52.7%, 66.2%] |
| ppo_base | 73.3% | 73.7% | 76.0% | 74.3% ± 1.5% | [70.7%, 77.9%] |
| ppo_om | 26.0% | 27.3% | 27.0% | 26.8% ± 0.7% | [25.1%, 28.5%] |

## 长度与胜率

- dqn_base: length ↔ win 相关 0.342; length ↔ steps 相关 0.673
- dqn_om: length ↔ win 相关 0.165; length ↔ steps 相关 0.801
- ppo_base: length ↔ win 相关 0.324; length ↔ steps 相关 0.871
- ppo_om: length ↔ win 相关 0.287; length ↔ steps 相关 0.635

## 训练记录

- dqn_base: {'algorithm': 'dqn_base', 'episodes': 3000, 'seconds': 1050.7525183920002, 'seed': 2026}
- dqn_om: {'algorithm': 'dqn_om', 'episodes': 3000, 'seconds': 962.540266303, 'seed': 2026}
- ppo_base: {'algorithm': 'ppo_base', 'updates': 500, 'total_steps': 1024000, 'seconds': 10078.645334112, 'seed': 2026}
- ppo_om: {'algorithm': 'ppo_om', 'updates': 500, 'total_steps': 1024000, 'seconds': 10223.932694174, 'seed': 2026}

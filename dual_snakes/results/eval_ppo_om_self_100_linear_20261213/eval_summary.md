# 双蛇 round-robin 评估

- eval seeds: [4321]
- games per pair: 100
- policies: ppo_om, ppo_om
- eval seconds: 193.13

| model | games | wins | losses | draws | win rate | 95% CI | mean score | mean length |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| ppo_om | 100 | 100 | 0 | 0 | 100.0% | [96.3%, 100.0%] | 77.6 | 10.48 |

## 胜率矩阵（行 vs 列，A/B 换座后）

| A \ B | ppo_om | ppo_om |
|---|---:|---:|
| ppo_om | — | — |
| ppo_om | — | — |

## 两两对局

| A | B | games | A wins | B wins | draws | A win rate | A 95% CI | B win rate | B 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| ppo_om | ppo_om | 100 | 100 | 100 | 0 | 100.0% | [96.3%, 100.0%] | 100.0% | [96.3%, 100.0%] |

## 多 seed 稳定性（每个 seed 的胜率）

| model | 4321 | mean ± std | 95% CI |
|---|---:|---|---|
| ppo_om | 100.0% | 100.0% ± 0.0% | [100.0%, 100.0%] |

## 长度与胜率

- ppo_om: length ↔ win 相关 0.000; length ↔ steps 相关 0.899

# DQN-Base vs DQN-OM

- games: 200 (100 per orientation)
- seed: 33000
- A: `/mnt/d/workspace/final/snake32_annotated_project/multi-agent/results/dqn_base_latest.pt`
- B: `/mnt/d/workspace/final/snake32_annotated_project/multi-agent/results/dqn_om_latest.pt`

| model | wins | losses | draws | win rate | decisive | mean score | mean length |
|---|---:|---:|---:|---:|---:|---:|---:|
| DQN-Base | 50 | 144 | 6 | 25.0% | 25.8% | 31.8 | 7.0 |
| DQN-OM | 144 | 50 | 6 | 72.0% | 74.2% | 60.5 | 7.9 |

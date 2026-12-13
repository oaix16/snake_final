# PPO-OM vs PPO-Base

- games: 400 (200 per orientation)
- seed: 33000
- PPO-OM: `/mnt/d/workspace/final/snake32_annotated_project/multi-agent/results/ppo_om.pt`
- PPO-Base: `/mnt/d/workspace/final/snake32_annotated_project/multi-agent/results/ppo_base.pt`

| model | wins | losses | draws | win rate | decisive | mean score | mean length |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-OM | 190 | 188 | 22 | 47.5% | 50.3% | 73.1 | 9.5 |
| PPO-Base | 188 | 190 | 22 | 47.0% | 49.7% | 68.9 | 10.0 |

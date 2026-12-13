# Model statistics

## dqn_base  (n=100)

- wins: A 37.0%, B 56.0%, draw 7.0%
- mean length: winner 6.6, loser 6.1
- mean length A/B: 5.5 / 7.0; mean steps 115.3
- length difference vs win correlation: 0.090

| final length | games | win rate |
|---|---:|---:|
| 3-5 | 81 | 37.0% |
| 6-9 | 106 | 52.8% |
| 10-14 | 13 | 53.8% |
| 15-19 | 0 | 0.0% |
| 20+ | 0 | 0.0% |

| death cause | count |
|---|---:|
| self body (自己撞自己) | 20 |
| wall / obstacle | 28 |
| hit opponent body (自己撞对方) | 27 |
| opponent hit my body (敌方撞自己) | 27 |
| head-on | 44 |
| mutual body hit | 0 |

## dqn_om  (n=100)

- wins: A 55.0%, B 40.0%, draw 5.0%
- mean length: winner 13.7, loser 11.4
- mean length A/B: 13.1 / 11.5; mean steps 294.9
- length difference vs win correlation: 0.427

| final length | games | win rate |
|---|---:|---:|
| 3-5 | 23 | 21.7% |
| 6-9 | 40 | 27.5% |
| 10-14 | 81 | 55.6% |
| 15-19 | 33 | 57.6% |
| 20+ | 23 | 65.2% |

| death cause | count |
|---|---:|
| self body (自己撞自己) | 51 |
| wall / obstacle | 18 |
| hit opponent body (自己撞对方) | 14 |
| opponent hit my body (敌方撞自己) | 14 |
| head-on | 28 |
| mutual body hit | 0 |

## ppo_base  (n=100)

- wins: A 40.0%, B 51.0%, draw 9.0%
- mean length: winner 11.2, loser 9.4
- mean length A/B: 9.4 / 10.1; mean steps 206.1
- length difference vs win correlation: 0.479

| final length | games | win rate |
|---|---:|---:|
| 3-5 | 49 | 18.4% |
| 6-9 | 59 | 45.8% |
| 10-14 | 59 | 61.0% |
| 15-19 | 25 | 60.0% |
| 20+ | 8 | 50.0% |

| death cause | count |
|---|---:|
| self body (自己撞自己) | 32 |
| wall / obstacle | 2 |
| hit opponent body (自己撞对方) | 29 |
| opponent hit my body (敌方撞自己) | 29 |
| head-on | 72 |
| mutual body hit | 2 |


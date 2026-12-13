# 单蛇与双蛇强化学习：环境、算法与计算评估

**数据科学中的计算机技能 · Final Project**

本项目把单蛇与双蛇贪吃蛇实现为可复现的强化学习计算问题：单蛇是 23 维状态的
MDP，双蛇是 45 维局部观测、94 维联合状态的同时行动 Markov 博弈。项目实现了
DQN、PPO、DQN-Base、DQN-OM、PPO-Base、PPO-OM，并在 1,024,000 环境步预算下
比较得分、胜率、蛇长和训练成本。

---

## 1. 提交信息与代码结构

| 项目 | 内容 |
|---|---|
| GitHub 仓库 | `https://github.com/oaix16/snake_final` |
| 最终 commit | `<commit-id>`（提交前运行 `git rev-parse HEAD` 替换） |
| 成员 | 刘一笑（学号：2026001408）、陈洺琪（学号：2026001405） |
| 分工 | 刘一笑：DQN算法理论分析与实现；陈洺琪：PPO算法理论分析与实现 |
| 课程 | 数据科学中的计算机技能 |
| 日期 | 2026-12-15 |

代码结构为：

```text
snake_final/
├── common.py                  # 动作/方向、心形、障碍、数值规则、网格/BFS、通用训练工具
├── single_snake/
│   ├── env.py                 # 单蛇环境（23 维状态）
│   ├── dqn.py                 # DQN 网络、训练、评估、CLI
│   ├── ppo.py                 # PPO actor-critic、GAE、训练、评估
│   ├── evaluate.py            # 单蛇多 seed 评估
│   └── gui.py                 # 单蛇 GUI
└── dual_snakes/
    ├── env.py                 # 双蛇环境（45/94 维、同时行动、t=1 碰撞）
    ├── dqn_base.py            # DQN-Base（94→18、maximin）
    ├── dqn_om.py              # DQN-OM（对手网络 + 期望 Q）
    ├── ppo_base.py            # PPO-Base（共享 45 维 actor-critic）
    ├── ppo_om.py              # PPO-OM（45 维 + 线性 p_opp 条件层）
    ├── evaluate.py            # 六对 round-robin/单对评估
    ├── gui.py                 # 双蛇 GUI
    └── results/               # 模型、日志、评估结果与归档实验
```

模块复用关系：

```text
common.py
├── single_snake/env.py、dual_snakes/env.py
├── single_snake/dqn.py（ReplayBuffer 等）
├── single_snake/ppo.py（ActorCritic / GAE / PPO 更新）
│   └── dual_snakes/ppo_base.py（复用 ActorCritic / compute_gae）
│       └── dual_snakes/ppo_om.py（复用 rollout / 评估 / 保存）
└── dual_snakes/dqn_base.py
    └── dual_snakes/dqn_om.py（复用 Q 网络 / 回放 / save/load）
```

---

## 2. 项目速览

实验设置与主要结果如下，算法描述参照report.pdf：

```text
单蛇：32×32、48 障碍、23 维状态、3 个相对动作
      DQN 与 PPO；100 局评估
      DQN 均分 357.8，PPO 均分 268.8

双蛇：45 维局部观测 / 94 维联合状态、9 个联合动作
      DQN-Base / DQN-OM / PPO-Base / PPO-OM
      六对算法各 300 局（3 seeds × 100，A/B 换座）
```

双蛇主要结果（每对 300 局）：

| 对局 | A 胜 | B 胜 | 平 | 均分 A/B | 均长 A/B |
|---|---:|---:|---:|---:|---:|
| DQN-Base vs DQN-OM | 28.3% | 69.7% | 2.0% | 25.6/49.6 | 6.62/6.77 |
| DQN-OM vs PPO-Base | 32.7% | 64.3% | 3.0% | 58.1/94.9 | 9.00/11.23 |
| DQN-Base vs PPO-Base | 25.3% | 71.0% | 3.7% | 26.2/65.2 | 6.05/8.17 |
| DQN-Base vs PPO-OM | 22.0% | 72.7% | 5.3% | 20.2/51.6 | 5.91/6.85 |
| DQN-OM vs PPO-OM | 31.3% | 67.3% | 1.3% | 59.5/100.2 | 9.32/11.62 |
| PPO-Base vs PPO-OM | 49.3% | 46.0% | 4.7% | 65.2/62.3 | 9.28/9.24 |

当前 PPO-OM 是 **45 维线性加和版本**：

```text
p_opp = softmax(g(o_opp))
logits = policy_head(trunk(o)) + W_c * p_opp + b_c
```

`W_c,b_c` 零初始化，旧 45D checkpoint 可直接加载。48D concat 的 PB48 只作为
归档实验保存在 `snake_final/dual_snakes/results/NN48/`，不是当前结果。

---

## 3. 环境与依赖

### 3.1 硬件与软件

| 项目 | 版本/配置 |
|---|---|
| 训练/评估 | WSL Ubuntu + AMD Radeon RX 9070 |
| Python | 3.10+ |
| PyTorch | 2.15.0+rocm10.0 |
| NumPy | 2.5.4 |
| 可选 | matplotlib（本机未安装，评估图跳过） |
| GUI | Python 标准库 Tkinter |

完整训练在 RX 9070 上约 **13.5 小时**（四个双蛇模型合计 48,691.8 s），
六对 300 局评估约 **0.5–1 小时**。计时为墙钟，包含环境 step，未做预热或
GPU synchronize，因此适合同机比较，不作为 GPU 吞吐基准。

### 3.2 安装

```powershell
python -m pip install numpy torch
```

如需画图：

```powershell
python -m pip install matplotlib
```

项目没有外部数据集；地图、心形和障碍在运行时由固定 seed 生成。

---

## 4. 快速运行示例

以下命令不需要 checkpoint，约 1 秒内跑完，用于确认环境和评估脚本可用：

```powershell
python snake_final/dual_snakes/evaluate.py `
  --policies random,heuristic `
  --games 4 --eval-seeds 1 --no-plots `
  --output-dir $env:TEMP\dual_smoke
```

预期输出类似：

```text
games=4 eval=0.19s
heuristic: 100.0% ... score=12.5
random: 0.0% ... score=0.0
```

输出目录包含：

```text
eval_details.csv
eval_summary.json
eval_summary.md
```

### 4.1 语法检查

```powershell
python -m compileall -q snake_final
```

### 4.2 单蛇评估（需要 checkpoint）

```powershell
python snake_final/single_snake/evaluate.py `
  --episodes 100 --eval-seeds 4321,4322,4323
```

### 4.3 双蛇六对评估（每对 300 局）

```powershell
python snake_final/dual_snakes/evaluate.py `
  --no-heuristic `
  --games 100 --eval-seeds 4321,4322,4323 `
  --device cuda
```

`--games 100` 是每 seed 100 局，三个 seed 合计 300 局；A/B 换座。

### 4.4 单对示例：PPO-Base vs PPO-OM

```powershell
python snake_final/dual_snakes/evaluate.py `
  --policies ppo_base,ppo_om --no-heuristic `
  --games 100 --eval-seeds 4321,4322,4323 `
  --device cuda `
  --output-dir snake_final/dual_snakes/results/eval_ppo_base_vs_ppo_om_linear_300
```

### 4.5 训练命令

```powershell
# 单蛇
python snake_final/single_snake/dqn.py --episodes 1500 --seed 2026
python snake_final/single_snake/ppo.py --updates 200 --rollout-steps 512 --envs 8 --ppo-epochs 10 --seed 2026

# 双蛇 DQN：按环境步训练
python snake_final/dual_snakes/dqn_base.py --max-env-steps 1024000 --device cuda --seed 2026
python snake_final/dual_snakes/dqn_om.py --max-env-steps 1024000 --device cuda --seed 2026

# 双蛇 PPO：500 updates
python snake_final/dual_snakes/ppo_base.py --updates 500 --rollout-steps 2048 --device cuda
python snake_final/dual_snakes/ppo_om.py --updates 500 --rollout-steps 2048 --device cuda
```

`*_meta.json` 里的 `episodes=3000` 是单段 resume 的日志配置，不是总训练局数。
实际累计为：

| 模型 | 总环境步 | 累计局数 | 训练时间 |
|---|---:|---:|---:|
| DQN-Base | 1,024,000 | 25,861 | 9,935.7 s |
| DQN-OM | 1,024,000 | 9,198 | 17,712.3 s |
| PPO-Base | 1,024,000 | 8,336 | 10,078.6 s |
| PPO-OM | 1,024,000 | 7,917 | 10,965.2 s |

---


## 5. 正确性与验证

- **状态/动作形状**：单蛇 23、双蛇局部 45/联合 94、联合动作 9；
  DQN 输出 18（A 9 + B 9）、PPO 输出 3 logits + 1 V；
- **碰撞**：按 t=1 的移动后身体判定；吃心/增长时不缩短，进入旧蛇头格算
  撞身体；进入本步被移除的末格不算；
- **奖励**：训练只使用固定 reward；默认 `score_reward_scale=0`，分数转移只
  改变游戏积分，不进入 loss；
- **checkpoint**：当前 PPO-OM 为 45D + `cond_weight`；读取时检查
  `input_dim=45`，并确认不是 48D PB48；
- **评估**：固定 seed 4321/4322/4323，每 seed 100 局，A/B 换座，同一张地图
  各打一局；评估脚本只加载 checkpoint，不更新模型；
- **回归检查**：`python -m compileall -q snake_final`；固定 seed 重跑
  PPO-Base vs PPO-OM 300 局，结果与记录一致（49.3% vs 46.0%）。

本仓库没有额外的 pytest 单元测试套件；正确性主要依靠形状断言、固定 seed
评估和上述回归检查。

---

## 6. 结果记录

| 结果 | 位置 |
|---|---|
| 单蛇评估 | `snake_final/single_snake/results/` |
| 双蛇训练日志/模型 | `snake_final/dual_snakes/results/<algo>_*` |
| 六对 300 局 | 见 `results/eval_*` 目录 |
| PPO-OM 三对最新结果 | `eval_dqn_base_vs_ppo_om_linear_300_20261213/`、`eval_dqn_om_vs_ppo_om_linear_300_20261213/`、`eval_ppo_base_vs_ppo_om_linear_300/` |
| PPO-OM self-play（含长度） | `eval_ppo_om_self_100_linear_20261213/` |
| PB48 归档 | `results/NN48/` |

主要数字：

- 单蛇 DQN 357.8 vs PPO 268.8；
- DQN-OM vs DQN-Base：69.7% vs 28.3%；
- PPO-Base vs DQN-Base：71.0% vs 25.3%；
- PPO-OM vs DQN-Base：72.7% vs 22.0%；
- PPO-OM vs DQN-OM：67.3% vs 31.3%；
- PPO-Base vs PPO-OM：49.3% vs 46.0%（基本持平）；
- PPO-OM 100 局 self-play：54/46/0，均长 10.48/11.16，均步数 250.0。

---

## 7. 外部代码、数据与复用

- **数据**：无外部数据集；地图/障碍/心形由环境运行时生成，seed 记录在评估明细中。
- **外部库**：PyTorch（BSD）、NumPy（BSD）、TikZ/LaTeX（排版）、Tkinter（标准库）；
  遵循各自许可证。
- **复用**：项目在原单蛇/双蛇课程项目骨架上重构；规则、GUI 框架和旧 checkpoint
  格式沿用，算法、训练/评估脚本、PPO-OM 条件层和本 README 重新整理。
- **论文参考**：DQN（Mnih et al., 2015）、PPO（Schulman et al., 2017）、
  MADDPG/多智能体 actor-critic（Lowe et al., 2017）；代码按论文公式实现，
  未复制第三方仓库代码。
- **许可**：本仓库代码仅用于课程 Final Project，未额外声明开源许可证；如需
  公开复用，请先补充许可证。

---

## 8. 已知限制

- 训练 seed 只有 2026；三 seed 是评估 seed，不是独立训练 seed；
- PPO-OM 只做了线性条件层，没有条件层容量/权重消融；
- PPO-OM self-play 只有 100 局单 seed；
- 没有 GPU 预热、synchronize 或独立推理基准；
- 单蛇死因未记录；未做棋盘/障碍/hidden 宽度扫描；
- PPO-OM 与 PPO-Base 直接对战 49.3%/46.0%，CI 重叠，不能判定谁整体更强。


---

## 9. AI 使用声明

本项目使用 **DeepSeek Harness（DeepSeek）** 作为 AI 编程助手，覆盖整个项目，
主要用于：

- 代码结构重构、评估脚本和 GUI 的整理；
- 训练/评估命令、结果表格和 README/报告/PPT 的排版；
- 代码审查、checkpoint 维度检查和结果复跑。

验证方式：

- 人工逐段检查环境规则、奖励和算法实现；
- `python -m compileall -q snake_final`；
- 固定 seed 重跑评估，与 `results/` 中记录对比；
- 检查 PPO-OM checkpoint 的 `input_dim=45` 和 `cond_weight`，排除 PB48；
- 报告/表格中的数字按 `results/` 和脚本输出复核，AI 未参与虚构实验数据。


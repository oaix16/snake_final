# [26-12-10; 18:05] 新建：snake_final 单蛇 DQN（网络 / 智能体 / 训练 / 评估 / CLI）。
"""单蛇 DQN：网络、经验回放智能体、训练循环、评估与命令行。

从 ``single_snake/snake_rl.py`` 迁移，只保留 DQN 相关部分：
- 环境与状态维度来自 ``env``（make_env / STATE_DIM）；
- 回放、日志、seed、epsilon、原子保存等通用工具来自 ``common``；
- checkpoint 兼容旧文件：旧 ``DQNAgent.save`` 把网络权重写在
  ``model_state_dict`` 键下，本文件原样保留该键（并额外写入 ``config``
  记录 hidden / 超参数），旧 ``load`` 只读 ``model_state_dict``，因此新旧互读。

用法：
  python snake_final/single_snake/dqn.py --episodes 1500
  python snake_final/single_snake/dqn.py --evaluate --model snake_final/single_snake/results/dqn_snake.pt

默认直接训练；评估用 ``--evaluate``，与单蛇 PPO 的入口保持一致。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# [26-12-10; 18:05] snake_final/ 提供 common.py，本目录提供 env.py；两种路径都加入
# sys.path，脚本直接运行、被 GUI 以 `from dqn import ...` 导入时都能找到依赖。
_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_PACKAGE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
import torch
from torch import nn, optim

from common import (
    ACTION_COUNT,
    CSVLogger,
    ReplayBuffer,
    atomic_torch_save,
    epsilon_at,
    format_duration,
    load_torch,
    set_seed,
    summarize_single_rows,
    write_json,
)
from env import STATE_DIM, heuristic_action, make_env

# [26-12-10; 18:05] 默认结果目录与脚本同目录：训练 / 评估在任意 CWD 下都写同一处。
RESULTS_DIR = _PACKAGE_DIR / "results"


#%% --- 功能：DQN 网络与智能体 --- [26-12-10; 18:05]
class DQNNetwork(nn.Module):
    """两层 128 隐单元的全连接 Q 网络，输出 3 个相对动作的 Q 值。"""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, ACTION_COUNT),
        )

    def forward(self, states):
        return self.net(states)


class DQNAgent:
    """ε-greedy 行为 + 目标网络的 DQN 智能体。

    hidden 默认 128，与旧 checkpoint 的输入/隐藏层形状一致；旧文件构造
    DQNAgent() 时不传 hidden，因此保持默认值即可直接加载。
    """

    def __init__(
        self,
        batch_size=64,
        capacity=100000,
        gamma=0.99,
        learning_rate=1e-3,
        device=None,
        hidden=128,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hidden = int(hidden)
        self.batch_size = int(batch_size)
        self.capacity = int(capacity)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)
        self.online = DQNNetwork(hidden=self.hidden).to(self.device)
        self.target = DQNNetwork(hidden=self.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = optim.Adam(
            self.online.parameters(), lr=self.learning_rate)
        # [26-12-10; 18:05] 复用 common.ReplayBuffer，不再在本文件里重复实现 deque。
        self.memory = ReplayBuffer(self.capacity)
        self.updates = 0

    def act(self, state, epsilon=0.0):
        # ε-greedy：以小概率随机探索，其余时间选择 Q 值最大的动作。
        if np.random.random() < epsilon:
            return int(np.random.randint(ACTION_COUNT))
        with torch.no_grad():
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32,
                device=self.device).unsqueeze(0)
            return int(self.online(state_tensor).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(state, action, reward, next_state, done)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None
        batch = self.memory.sample(self.batch_size)
        states = torch.as_tensor(
            batch["state"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(
            batch["action"], dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(
            batch["reward"], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(
            batch["next_state"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(
            batch["done"], dtype=torch.float32, device=self.device)

        # 仅取实际执行动作对应的 Q(s,a)，其他动作不参与本次回归。
        q_values = self.online(states).gather(
            1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            # 目标网络生成自举目标；终止状态不累计下一状态价值。
            next_q = self.target(next_states).max(dim=1).values
            targets = rewards + self.gamma * (1.0 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 500 == 0:
            # 延迟同步可降低目标值随在线网络快速变化造成的不稳定。
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path):
        """与旧格式兼容的 checkpoint。"""
        # [26-12-10; 18:05] 旧文件写 algorithm/state_dim/action_dim/model_state_dict；
        # 这里全部保留，另加 config（hidden 等），旧 load 只读 model_state_dict 不受影响。
        atomic_torch_save({
            "algorithm": "DQN",
            "state_dim": STATE_DIM,
            "action_dim": ACTION_COUNT,
            "model_state_dict": self.online.state_dict(),
            "config": {
                "hidden": self.hidden,
                "batch_size": self.batch_size,
                "capacity": self.capacity,
                "gamma": self.gamma,
                "learning_rate": self.learning_rate,
            },
        }, path)

    def load(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"找不到 DQN 模型：{path}")
        checkpoint = load_torch(path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        config = checkpoint.get("config") or {}
        hidden = int(checkpoint.get("hidden", config.get("hidden", self.hidden)))
        if hidden != self.hidden:
            # [26-12-10; 18:05] 旧 checkpoint 默认 128；若 config 记录了别的宽度，
            # 按记录重建网络，避免 load_state_dict 形状不匹配。
            self.hidden = hidden
            self.online = DQNNetwork(hidden=hidden).to(self.device)
            self.target = DQNNetwork(hidden=hidden).to(self.device)
            self.optimizer = optim.Adam(
                self.online.parameters(), lr=self.learning_rate)
        self.online.load_state_dict(state_dict)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        return checkpoint
#%% --- 功能：DQN 网络与智能体（结束）---


#%% --- 功能：跑局与评估 --- [26-12-10; 18:05]
def _run_episodes(env, episodes, act):
    """用给定动作函数跑若干局，返回每局明细。"""
    rows = []
    for episode in range(1, int(episodes) + 1):
        state = env.reset()
        done = False
        total_reward = 0.0
        info = env.info()
        while not done:
            action = int(act(state, env))
            result = env.step(action)
            state = result.state
            done = result.done
            info = result.info
            total_reward += float(result.reward)
        rows.append({
            "episode": episode,
            "score": int(info["score"]),
            "steps": int(info["steps"]),
            "length": int(info["length"]),
            "return": float(total_reward),
        })
    return rows


def evaluate_agent(agent, episodes=100, seed=4321, eval_epsilon=0.0, env=None):
    """确定性（默认 ε=0）评估 DQN 智能体，返回统计字典。"""
    if env is None:
        env = make_env(seed=seed)
    rows = _run_episodes(
        env, episodes, lambda state, _env: agent.act(state, eval_epsilon))
    summary = summarize_single_rows(rows)
    summary["eval_epsilon"] = float(eval_epsilon)
    summary["seed"] = int(seed)
    return summary


def evaluate(
    algo="dqn",
    model_path=None,
    episodes=100,
    seed=4321,
    results_dir=RESULTS_DIR,
    eval_epsilon=0.0,
    device=None,
):
    """评估 DQN，并同时跑 random / heuristic 基线。

    只保留 DQN 一种模型（PPO 见 ppo.py）；输出文件名与旧
    snake_rl.evaluate 一致：dqn_evaluation_results.csv / dqn_evaluation_summary.json，
    汇总 JSON 仍是 {policy: {mean_score, std_score, ...}}，保持 analyze_results.py 兼容。
    """
    if algo != "dqn":
        raise ValueError("dqn.py 只评估 DQN；PPO 请用 ppo.py --evaluate")
    agent = DQNAgent(device=device)
    agent.load(model_path or (RESULTS_DIR / "dqn_snake.pt"))

    # 旧实现让三种策略共用同一个 env（地图随 reset 推进），这里保持同一口径。
    env = make_env(seed=seed)
    rng = np.random.default_rng(seed)
    policies = {
        "random": lambda _state, _env: int(rng.integers(0, ACTION_COUNT)),
        "heuristic": lambda _state, env_: heuristic_action(env_),
        "dqn": lambda state, _env: agent.act(state, eval_epsilon),
    }

    all_rows = []
    summary = {}
    for name, policy in policies.items():
        rows = _run_episodes(env, episodes, policy)
        summary[name] = summarize_single_rows(rows)
        all_rows.extend([[name, row["episode"], row["score"], row["steps"],
                          row["length"]] for row in rows])
        print(
            f"{name}: mean={summary[name]['mean_score']:.2f}, "
            f"std={summary[name]['std_score']:.2f}, "
            f"max={summary[name]['max_score']}, "
            f"min={summary[name]['min_score']}")

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = CSVLogger(
        output_dir / f"{algo}_evaluation_results.csv",
        ["policy", "episode", "score", "steps", "final_length"],
    )
    try:
        for row in all_rows:
            logger.log(dict(zip(
                ["policy", "episode", "score", "steps", "final_length"],
                row)))
    finally:
        logger.close()
    summary_path = output_dir / f"{algo}_evaluation_summary.json"
    write_json(summary_path, summary)
    print(f"评估明细：{output_dir / f'{algo}_evaluation_results.csv'}")
    print(f"DQN evaluation epsilon：{eval_epsilon:.3f}")
    return summary
#%% --- 功能：跑局与评估（结束）---


#%% --- 功能：DQN 训练循环 --- [26-12-10; 18:05]
def train_dqn(
    episodes=1500,
    seed=2026,
    results_dir=RESULTS_DIR,
    lr=1e-3,
    gamma=0.99,
    batch_size=64,
    capacity=100000,
    epsilon_end=0.03,
    epsilon_decay_steps=60000,
    hidden=128,
    device=None,
    eval_every=0,
    eval_episodes=20,
    eval_epsilon=0.0,
    save_every=250,
    log_every=50,
    verbose=True,
):
    """DQN 主训练循环：经验回放 + ε 衰减 + 定期保存。

    日志列名、模型文件名（dqn_snake.pt / dqn_latest.pt）与旧
    single_snake/snake_rl.train_dqn 完全一致；eval_every>0 时额外做确定性评估，
    评估分数刷新时写 dqn_best.pt（默认关闭，旧行为不变）。
    """
    set_seed(seed)
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(seed=seed)
    agent = DQNAgent(
        batch_size=batch_size,
        capacity=capacity,
        gamma=gamma,
        learning_rate=lr,
        device=device,
        hidden=hidden,
    )
    log_path = output_dir / "dqn_training_log.csv"
    model_path = output_dir / "dqn_snake.pt"
    logger = CSVLogger(log_path, [
        "episode", "score", "steps", "length", "return",
        "epsilon", "mean_loss", "global_step",
    ])
    global_step = 0
    best_score = -float("inf")
    epsilon = epsilon_end
    start = time.perf_counter()
    print(f"[DQN] device={agent.device} results={output_dir}")
    print(f"[DQN] 共 {episodes} 局，状态 {STATE_DIM} 维，hidden={hidden}")
    try:
        for episode in range(1, int(episodes) + 1):
            state = env.reset()
            done = False
            total_reward = 0.0
            losses = []
            info = env.info()
            while not done:
                epsilon = epsilon_at(
                    global_step, epsilon_decay_steps, epsilon_end)
                action = agent.act(state, epsilon)
                result = env.step(action)
                agent.remember(
                    state, action, result.reward, result.state, result.done)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                state = result.state
                done = result.done
                total_reward += float(result.reward)
                info = result.info
                global_step += 1
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            logger.log({
                "episode": episode,
                "score": info["score"],
                "steps": info["steps"],
                "length": info["length"],
                "return": total_reward,
                "epsilon": epsilon,
                "mean_loss": mean_loss,
                "global_step": global_step,
            })
            if verbose and (episode % max(1, log_every) == 0
                            or episode == episodes):
                print(
                    f"DQN episode={episode}, score={info['score']}, "
                    f"steps={info['steps']}, epsilon={epsilon:.3f}, "
                    f"loss={mean_loss:.4f}")
            if save_every > 0 and episode % save_every == 0:
                agent.save(output_dir / "dqn_latest.pt")
            if eval_every > 0 and episode % eval_every == 0:
                summary = evaluate_agent(
                    agent, episodes=eval_episodes, seed=seed + 10007,
                    eval_epsilon=eval_epsilon, env=make_env(seed=seed + 10007))
                if verbose:
                    print(
                        f"[DQN eval @ {episode}] "
                        f"mean={summary['mean_score']:.2f} "
                        f"max={summary['max_score']}")
                if summary["mean_score"] > best_score:
                    best_score = summary["mean_score"]
                    agent.save(output_dir / "dqn_best.pt")
    finally:
        logger.close()

    agent.save(model_path)
    elapsed = time.perf_counter() - start
    metadata = {
        "algorithm": "DQN",
        "seed": seed,
        "episodes": episodes,
        "global_steps": global_step,
        "seconds": elapsed,
        "lr": lr,
        "gamma": gamma,
        "batch_size": batch_size,
        "capacity": capacity,
        "hidden": hidden,
        "epsilon_end": epsilon_end,
        "epsilon_decay_steps": epsilon_decay_steps,
        "torch_device": str(agent.device),
        "model": str(model_path),
        "log": str(log_path),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    if best_score > -float("inf"):
        metadata["best_eval_mean_score"] = best_score
    write_json(output_dir / "dqn_training_metadata.json", metadata)
    if verbose:
        print(f"DQN 训练完成：{format_duration(elapsed)}；模型：{model_path}")
    return metadata
#%% --- 功能：DQN 训练循环（结束）---


#%% --- 功能：快速自检（已停用）--- [26-12-12; 18:33]
# [26-12-12; 18:33] 停用冒烟自检：不再维护 smoke 入口，保留代码备查。
# def smoke_test():
#     """验证环境接口、回放学习与动作选择；不写任何文件。"""
#     set_seed(2026)
#     env = make_env(seed=2026)
#     state = env.reset()
#     assert state.shape == (STATE_DIM,)
#     result = env.step(0)
#     assert result.state.shape == (STATE_DIM,)
#     assert result.info["steps"] == 1
#
#     agent = DQNAgent(batch_size=4, device="cpu")
#     for _ in range(8):
#         agent.remember(
#             np.zeros(STATE_DIM, dtype=np.float32), 0, 0.0,
#             np.zeros(STATE_DIM, dtype=np.float32), False)
#     assert agent.learn() is not None
#     assert agent.act(state) in (0, 1, 2)
#     print("DQN smoke test passed.")
#%% --- 功能：快速自检（结束）---


#%% --- 功能：命令行入口 --- [26-12-10; 18:05]
def build_parser():
    parser = argparse.ArgumentParser(description="单蛇 DQN 训练 / 评估")
    # [26-12-12; 18:33] 精简：默认训练，评估统一用 --evaluate。
    parser.add_argument(
        "--evaluate", action="store_true", help="只评估，不训练")
    parser.add_argument(
        "--episodes", type=int, default=1500, help="训练局数")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--device", default=None)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument(
        "--lr", "--learning-rate", dest="learning_rate",
        type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--epsilon-decay-steps", type=int, default=60000)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-epsilon", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--model", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.evaluate:
        evaluate(
            algo="dqn",
            model_path=args.model,
            episodes=args.eval_episodes,
            seed=args.seed,
            results_dir=args.results_dir,
            eval_epsilon=args.eval_epsilon,
            device=args.device,
        )
    else:
        train_dqn(
            episodes=args.episodes,
            seed=args.seed,
            results_dir=args.results_dir,
            lr=args.learning_rate,
            gamma=args.gamma,
            batch_size=args.batch_size,
            capacity=args.capacity,
            epsilon_end=args.epsilon_end,
            epsilon_decay_steps=args.epsilon_decay_steps,
            hidden=args.hidden,
            device=args.device,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            save_every=args.save_every,
            log_every=args.log_every,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行入口（结束）---

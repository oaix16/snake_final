# [26-12-10; 18:15] 新建：snake_final 双蛇 DQN-Base（joint-action DQN，94 维状态，18 维 Q）。
"""DQN-Base：把一步看成 9 个联合动作的 joint-action DQN。

状态：94 维 = A 局部 45 + B 局部 45 + 4 个全局交互特征。
输出：18 个 Q = Q_A(9) + Q_B(9)。
目标：maximin，即

    y_A = r_A + gamma * max_a min_b Q_A'(s', a, b)
    y_B = r_B + gamma * max_b min_a Q_B'(s', a, b)

与旧 ``multi-agent/dqn_base.py`` 的差别只在实现：回放、seed、日志、保存等
通用设施来自 ``snake_final/common.py``，环境与奖励参数来自 ``env.py``；
网络结构、checkpoint 顶层键与训练/评估/CLI 行为保持不变。

运行：

    python snake_final/dual_snakes/dqn_base.py --episodes 3000 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

#%% --- 功能：导入与路径 --- [26-12-10; 18:15]
# [26-12-10; 18:15] snake_final/ 提供 common.py，本目录提供 env.py；两种路径都加入
# sys.path，脚本直接运行、被 GUI 以 `from dqn_base import ...` 导入时都能找到依赖。
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np
import torch
from torch import nn, optim

from common import (
    CSVLogger,
    JointReplayBuffer,
    add_common_args,
    atomic_torch_save,
    count_parameters,
    epsilon_at,
    format_duration,
    limit_gpu_memory,
    load_torch,
    print_start,
    resolve_device,
    set_seed,
    summarize,
    winner_of,
    write_json,
)
from env import (
    ACTION_COUNT,
    JOINT_STATE_DIM,
    DuelEnv,
    add_reward_args,
    make_env,
    reward_config_from_args,
)

JOINT_ACTION_COUNT = ACTION_COUNT ** 2
# [26-12-10; 18:15] 默认结果目录与脚本同目录：训练 / 评估在任意 CWD 下都写同一处。
RESULTS_DIR = _PACKAGE_DIR / "results"
#%% --- 功能：导入与路径（结束）---


#%% --- 功能：Q 网络与智能体 --- [26-12-10; 18:15]
class JointQNetwork(nn.Module):
    """94 维联合状态 -> 18 个联合 Q 的两层全连接网络。"""

    def __init__(self, input_dim=JOINT_STATE_DIM, hidden=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * JOINT_ACTION_COUNT),
        )

    def forward(self, states):
        return self.net(states)


class JointDQNAgent:
    """joint-action DQN：maximin 动作选择 + 目标网络。

    hidden 默认 192，与旧 checkpoint 的输入/隐藏层形状一致。
    ``q_targets`` 是 TD 目标的模板方法：DQN-OM 只覆盖它就能换成期望 Q，
    网络、回放、保存、日志等实现全部复用本类。
    """

    KIND = "multi_agent_dqn_base"

    def __init__(self, batch_size=64, capacity=100000, gamma=0.99,
                 learning_rate=5e-4, hidden=192, device=None):
        self.device = resolve_device(device)
        self.hidden = int(hidden)
        self.online = JointQNetwork(hidden=self.hidden).to(self.device)
        self.target = JointQNetwork(hidden=self.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = optim.Adam(
            self.online.parameters(), lr=float(learning_rate))
        # [26-12-10; 18:15] 复用 common.JointReplayBuffer，保留双方局部观测。
        self.memory = JointReplayBuffer(capacity)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.updates = 0

    def q_values(self, joint_state):
        self.online.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(joint_state, dtype=np.float32),
                device=self.device).unsqueeze(0)
            return self.online(tensor).squeeze(0).cpu().numpy()

    def act(self, joint_state, epsilon=0.0) -> int:
        if np.random.rand() < epsilon:
            return int(np.random.randint(JOINT_ACTION_COUNT))
        q = self.q_values(joint_state)
        q_a = q[:JOINT_ACTION_COUNT].reshape(ACTION_COUNT, ACTION_COUNT)
        q_b = q[JOINT_ACTION_COUNT:].reshape(ACTION_COUNT, ACTION_COUNT)
        action_a = int(q_a.min(axis=1).argmax())
        action_b = int(q_b.min(axis=0).argmax())
        return action_a * ACTION_COUNT + action_b

    def actions_for_env(self, env: DuelEnv):
        combo = self.act(env.joint_state(), 0.0)
        return combo // ACTION_COUNT, combo % ACTION_COUNT

    def remember(self, joint, combo, rewards, next_joint, done, obs, next_obs):
        self.memory.add(joint, combo, rewards, next_joint, done, obs, next_obs)

    def q_targets(self, batch):
        """maximin TD 目标；DQN-OM 用对手预测分布覆盖本方法。"""
        next_q = self.target(batch["next_joint"])
        next_a = next_q[:, :JOINT_ACTION_COUNT].view(
            -1, ACTION_COUNT, ACTION_COUNT)
        next_b = next_q[:, JOINT_ACTION_COUNT:].view(
            -1, ACTION_COUNT, ACTION_COUNT)
        value_a = next_a.min(dim=2).values.max(dim=1).values
        value_b = next_b.min(dim=1).values.max(dim=1).values
        rewards = batch["rewards"]
        dones = batch["done"]
        target_a = rewards[:, 0] + self.gamma * (1.0 - dones) * value_a
        target_b = rewards[:, 1] + self.gamma * (1.0 - dones) * value_b
        return target_a, target_b

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None
        batch = self.memory.sample(self.batch_size, self.device)
        q_all = self.online(batch["joint"])
        q_a = q_all.gather(1, batch["combo"][:, None]).squeeze(1)
        q_b = q_all.gather(
            1, (JOINT_ACTION_COUNT + batch["combo"])[:, None]).squeeze(1)
        with torch.no_grad():
            target_a, target_b = self.q_targets(batch)
        loss = (nn.functional.smooth_l1_loss(q_a, target_a)
                + nn.functional.smooth_l1_loss(q_b, target_b))
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 500 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def _payload(self, config=None):
        # [26-12-10; 18:15] 顶层键与旧 dqn_base.pt 逐项一致；DQN-OM 只追加 opponents。
        return {
            "kind": self.KIND,
            "input_dim": JOINT_STATE_DIM,
            "hidden": self.hidden,
            "action_dim": ACTION_COUNT,
            "joint_action_dim": JOINT_ACTION_COUNT,
            "model": self.online.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "config": config or {},
        }

    def save(self, path, config=None):
        atomic_torch_save(self._payload(config), path)

    def load(self, path):
        checkpoint = load_torch(path, map_location=self.device)
        hidden = int(checkpoint.get("hidden", self.hidden))
        if hidden != self.hidden:
            self.hidden = hidden
            self.online = JointQNetwork(hidden=hidden).to(self.device)
            self.target = JointQNetwork(hidden=hidden).to(self.device)
            self.optimizer = optim.Adam(
                self.online.parameters(), lr=5e-4)
        self.online.load_state_dict(checkpoint["model"])
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        optimizer_state = checkpoint.get("optimizer")
        if optimizer_state:
            try:
                self.optimizer.load_state_dict(optimizer_state)
            except (ValueError, KeyError):
                print("[resume] optimizer state 不兼容，使用新优化器")
        self.updates = int(checkpoint.get("updates", 0))
        return checkpoint
#%% --- 功能：Q 网络与智能体（结束）---


#%% --- 功能：评估 --- [26-12-10; 18:15]
def evaluate_agent(agent: JointDQNAgent, args, episodes=20,
                   seed=4321, opponent="self") -> dict:
    env = DuelEnv(
        grid_size=args.grid_size, obstacle_count=args.obstacles,
        max_steps=args.max_steps, seed=seed,
        reward_config=reward_config_from_args(args),
        single_death_ends_round=True,
    )
    rows = []
    for episode in range(1, int(episodes) + 1):
        env.reset(seed=seed + episode * 17)
        done = False
        info = env.info()
        while not done:
            q = agent.q_values(env.joint_state())
            q_a = q[:JOINT_ACTION_COUNT].reshape(
                ACTION_COUNT, ACTION_COUNT)
            action_a = int(q_a.min(axis=1).argmax())
            if opponent == "heuristic":
                action_b = env.heuristic_action(1)
            else:
                q_b = q[JOINT_ACTION_COUNT:].reshape(
                    ACTION_COUNT, ACTION_COUNT)
                action_b = int(q_b.min(axis=0).argmax())
            result = env.step((action_a, action_b))
            done = result.done
            info = result.info
        agents = info["agents"]
        rows.append({
            "episode": episode,
            "score_A": int(agents[0]["score"]),
            "score_B": int(agents[1]["score"]),
            "winner": winner_of(
                agents[0]["score"], agents[1]["score"],
                agents[0]["alive"], agents[1]["alive"]),
            "steps": int(info["steps"]),
            "body_hit": int(info["death_causes"].get("body_hit", 0)),
            "head_on": int(info["death_causes"].get("head_on", 0)),
        })
    summary = summarize(rows)
    summary["opponent"] = opponent
    summary["seed"] = seed
    return summary
#%% --- 功能：评估（结束）---


#%% --- 功能：训练入口 --- [26-12-10; 18:15]
def train(args) -> Path:
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = resolve_device(args.device)
    # [26-12-12; 13:27] 在创建模型前限制 PyTorch 显存分配。
    limit_gpu_memory(device, args.gpu_memory_gb)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print_start("DQN-Base", args, device, results_dir)

    env = make_env(args)
    agent = JointDQNAgent(
        batch_size=args.batch_size, capacity=args.capacity,
        gamma=args.gamma, learning_rate=args.lr,
        hidden=args.hidden, device=device,
    )
    print(f"parameters: {count_parameters(agent.online):,}")

    prior_step = 0
    if args.resume:
        agent.load(args.resume)
        print(f"[resume] {args.resume} (updates={agent.updates})")
        meta_path = results_dir / "dqn_base_meta.json"
        if meta_path.is_file():
            try:
                prior_step = int(json.loads(
                    meta_path.read_text(encoding="utf-8")
                ).get("global_step", 0))
            except (OSError, ValueError, TypeError):
                prior_step = 0
        if prior_step == 0:
            log_path = results_dir / "dqn_base_log.csv"
            if log_path.is_file():
                with log_path.open(encoding="utf-8-sig", newline="") as file:
                    last = None
                    for last in csv.DictReader(file):
                        pass
                if last and last.get("global_step"):
                    prior_step = int(float(last["global_step"]))
    if args.max_env_steps > 0 and prior_step >= args.max_env_steps:
        print(f"已到 {prior_step} 步，无需继续")
        return results_dir / "dqn_base.pt"

    log_path = results_dir / "dqn_base_log.csv"
    eval_path = results_dir / "dqn_base_eval.csv"
    model_path = results_dir / "dqn_base.pt"
    latest_path = results_dir / "dqn_base_latest.pt"
    best_path = results_dir / "dqn_base_best.pt"
    logger = CSVLogger(log_path, [
        "episode", "score_A", "score_B", "winner", "steps",
        "length_A", "length_B", "body_hit", "head_on", "kills_A", "kills_B",
        "return_A", "return_B", "epsilon", "mean_loss", "global_step",
        "episodes_per_second", "elapsed_seconds",
    ], resume=bool(args.resume))
    eval_logger = CSVLogger(eval_path, [
        "episode", "opponent", "win_A", "win_B", "draw",
        "mean_score_A", "mean_score_B", "mean_total", "mean_steps",
        "body_hit", "head_on",
    ], resume=bool(args.resume))
    config = {
        "algorithm": "dqn_base",
        "state_dim": JOINT_STATE_DIM,
        "action_dim": ACTION_COUNT,
        "joint_action_dim": JOINT_ACTION_COUNT,
        "hidden": args.hidden,
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "learning_rate": args.lr,
        "seed": args.seed,
        "episodes": args.episodes,
        "max_env_steps": args.max_env_steps,
        "resume": args.resume,
        "prior_steps": prior_step,
        "alpha": args.alpha,
        "beta": args.beta,
        "head_on_loss": args.head_on_loss,
        "wall_loss": args.wall_loss,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(results_dir / "dqn_base_meta.json", config)

    global_step = prior_step
    start = time.perf_counter()
    best_total = -float("inf")
    max_episodes = (args.episodes if args.max_env_steps <= 0
                    else 10 ** 9)
    try:
        for episode in range(1, max_episodes + 1):
            if (args.max_env_steps > 0
                    and global_step >= args.max_env_steps):
                break
            observations = env.reset()
            state = env.joint_state()
            done = False
            truncated = False
            returns = [0.0, 0.0]
            losses = []
            info = env.info()
            epsilon = 0.0
            while not done:
                if (args.max_env_steps > 0
                        and global_step >= args.max_env_steps):
                    truncated = True
                    break
                epsilon = epsilon_at(
                    global_step, args.epsilon_decay_steps, args.epsilon_end)
                combo = agent.act(state, epsilon)
                actions = (combo // ACTION_COUNT, combo % ACTION_COUNT)
                result = env.step(actions)
                agent.remember(
                    state, combo, result.rewards, result.joint_state,
                    result.done, observations, result.observations)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                returns[0] += result.rewards[0]
                returns[1] += result.rewards[1]
                state = result.joint_state
                observations = result.observations
                done = result.done
                info = result.info
                global_step += 1
                if (args.max_env_steps > 0
                        and global_step >= args.max_env_steps
                        and not done):
                    truncated = True
                    break

            if truncated:
                break

            agents = info["agents"]
            elapsed = time.perf_counter() - start
            row = {
                "episode": episode,
                "score_A": agents[0]["score"],
                "score_B": agents[1]["score"],
                "winner": winner_of(
                    agents[0]["score"], agents[1]["score"],
                    agents[0]["alive"], agents[1]["alive"]),
                "steps": info["steps"],
                "length_A": agents[0]["length"],
                "length_B": agents[1]["length"],
                "body_hit": info["death_causes"].get("body_hit", 0),
                "head_on": info["death_causes"].get("head_on", 0),
                "kills_A": agents[0]["kills"],
                "kills_B": agents[1]["kills"],
                "return_A": returns[0],
                "return_B": returns[1],
                "epsilon": epsilon,
                "mean_loss": float(np.mean(losses)) if losses else None,
                "global_step": global_step,
                "episodes_per_second": episode / max(1e-6, elapsed),
                "elapsed_seconds": elapsed,
            }
            logger.log(row)
            if episode % args.log_every == 0 or episode == args.episodes:
                print(
                    f"[{episode:>5}/{args.episodes}] "
                    f"A {row['score_A']:>4} : B {row['score_B']:<4} "
                    f"winner={row['winner']:<4} steps={row['steps']:>4} "
                    f"eps={epsilon:.3f} "
                    f"loss={row['mean_loss'] if row['mean_loss'] is not None else float('nan'):.4f} "
                    f"({row['episodes_per_second']:.2f} ep/s)",
                    flush=True)

            if args.eval_every > 0 and episode % args.eval_every == 0:
                summary = evaluate_agent(
                    agent, args, episodes=args.eval_episodes,
                    seed=args.seed + 10000, opponent=args.eval_opponent)
                eval_logger.log({"episode": episode, **summary})
                print(
                    f"[eval @ {episode}] opponent={summary['opponent']} "
                    f"win_A={summary['win_A']:.1%} "
                    f"mean_A={summary['mean_score_A']:.2f} "
                    f"mean_total={summary['mean_total']:.2f}",
                    flush=True)
                if summary["mean_total"] > best_total:
                    best_total = summary["mean_total"]
                    agent.save(best_path, config)

            if args.save_every > 0 and episode % args.save_every == 0:
                agent.save(latest_path, config)
    finally:
        logger.close()
        eval_logger.close()

    agent.save(model_path, config)
    agent.save(latest_path, config)
    config["seconds"] = time.perf_counter() - start
    config["global_step"] = global_step
    config["best_eval_total"] = (
        best_total if np.isfinite(best_total) else None)
    write_json(results_dir / "dqn_base_meta.json", config)
    print(f"完成：{model_path} | {format_duration(config['seconds'])}")
    return model_path
#%% --- 功能：训练入口（结束）---


#%% --- 功能：命令行 --- [26-12-10; 18:15]
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DQN-Base 训练")
    add_common_args(parser, RESULTS_DIR)
    add_reward_args(parser)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--epsilon-decay-steps", type=int, default=30000)
    parser.add_argument("--eval-opponent", choices=["self", "heuristic"],
                        default="self")
    parser.add_argument("--resume", default=None,
                        help="从 dqn_base checkpoint 继续训练")
    parser.add_argument("--max-env-steps", type=int, default=0,
                        help="总环境步预算；0 表示按 episodes 停止")
    parser.add_argument("--gpu-memory-gb", type=float, default=0,
                        help="PyTorch 显存分配上限（GiB）；0 表示不限制")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行（结束）---

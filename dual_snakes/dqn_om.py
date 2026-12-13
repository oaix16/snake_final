# [26-12-10; 18:15] 新建：snake_final 双蛇 DQN-OM（DQN-Base + 对手动作预测 + 期望最佳回应）。
"""DQN-OM：在 joint-action DQN 上加入对手建模。

Q 网络仍然是 94 -> 18，不把预测概率拼进状态，保证和 DQN-Base
只差“是否使用对手模型”。

对手模型：
    45 -> 64 -> 64 -> 3，输入对方局部观测，输出对方动作概率。

动作选择：
    Q_A^pi(s,a) = sum_b P_B(b) Q_A(s,a,b)
    a = argmax_a Q_A^pi

TD target 同样用预测分布做期望，而不是 max_b min_b。

本文件只实现对手模型与期望 Q；Q 网络、回放、保存、learn 主循环、日志与
评估汇总全部复用 ``dqn_base``。checkpoint 顶层键与旧 ``dqn_om.pt`` 一致：
kind / input_dim / hidden / action_dim / joint_action_dim / model / optimizer /
updates / opponents / config。

运行：

    python snake_final/dual_snakes/dqn_om.py --episodes 3000 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

#%% --- 功能：导入与路径 --- [26-12-10; 18:15]
# [26-12-10; 18:15] 同时加入 snake_final/ 与 dual_snakes/，保证 common、
# env 与 dqn_base 在脚本运行 / GUI 导入两种方式下都能解析。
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
    add_common_args,
    count_parameters,
    epsilon_at,
    format_duration,
    limit_gpu_memory,
    print_start,
    resolve_device,
    set_seed,
    summarize,
    winner_of,
    write_json,
)
# [26-12-10; 18:19] 精简：load_torch / atomic_torch_save 未使用，save/load 完全继承 dqn_base。
from env import (
    ACTION_COUNT,
    JOINT_STATE_DIM,
    LOCAL_STATE_DIM,
    DuelEnv,
    add_reward_args,
    make_env,
    reward_config_from_args,
)
from dqn_base import JOINT_ACTION_COUNT, JointDQNAgent

RESULTS_DIR = _PACKAGE_DIR / "results"
#%% --- 功能：导入与路径（结束）---


#%% --- 功能：对手动作模型 --- [26-12-10; 18:15]
class OpponentNetwork(nn.Module):
    """45 维对方局部观测 -> 3 个动作 logits。"""

    def __init__(self, input_dim=LOCAL_STATE_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, ACTION_COUNT),
        )

    def forward(self, states):
        return self.net(states)


class OpponentModel:
    """预测指定座位的对手动作；只保留训练与推理所需接口。"""

    def __init__(self, input_dim=LOCAL_STATE_DIM, hidden=64,
                 learning_rate=1e-3, capacity=30000, device=None):
        self.device = resolve_device(device)
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.network = OpponentNetwork(input_dim, hidden).to(self.device)
        self.optimizer = optim.Adam(
            self.network.parameters(), lr=float(learning_rate))
        self.memory = deque(maxlen=int(capacity))
        self.updates = 0

    def observe(self, state, action):
        self.memory.append((
            np.asarray(state, dtype=np.float32).copy(), int(action)))

    def predict(self, state) -> np.ndarray:
        self.network.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32),
                device=self.device).unsqueeze(0)
            probs = torch.softmax(self.network(tensor), dim=1)
        return probs.squeeze(0).cpu().numpy().astype(np.float32)

    def predict_batch(self, states) -> torch.Tensor:
        self.network.eval()
        with torch.no_grad():
            if isinstance(states, torch.Tensor):
                tensor = states.to(self.device).float()
            else:
                tensor = torch.as_tensor(
                    np.asarray(states, dtype=np.float32), device=self.device)
            return torch.softmax(self.network(tensor), dim=1)

    def update(self, batch_size=64):
        if len(self.memory) < max(8, int(batch_size)):
            return None
        batch = random.sample(
            self.memory, min(int(batch_size), len(self.memory)))
        states, actions = zip(*batch)
        states = torch.as_tensor(
            np.asarray(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(
            np.asarray(actions), dtype=torch.int64, device=self.device)
        logits = self.network(states)
        loss = nn.functional.cross_entropy(logits, actions)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def accuracy(self, sample_size=64):
        if len(self.memory) < 8:
            return float("nan")
        batch = random.sample(
            self.memory, min(int(sample_size), len(self.memory)))
        states, actions = zip(*batch)
        self.network.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(states), dtype=torch.float32, device=self.device)
            pred = self.network(tensor).argmax(dim=1).cpu().numpy()
        return float(np.mean(pred == np.asarray(actions)))
#%% --- 功能：对手动作模型（结束）---


#%% --- 功能：DQN-OM 智能体 --- [26-12-10; 18:15]
class OMDQNAgent(JointDQNAgent):
    """在 JointDQNAgent 上增加两个对手模型；只覆盖期望 Q 与动作入口。"""

    KIND = "multi_agent_dqn_om"

    def __init__(self, batch_size=64, capacity=100000, gamma=0.99,
                 learning_rate=5e-4, hidden=192, opponent_hidden=64,
                 opponent_lr=1e-3, device=None):
        super().__init__(
            batch_size=batch_size, capacity=capacity, gamma=gamma,
            learning_rate=learning_rate, hidden=hidden, device=device,
        )
        # [0] 预测 B，[1] 预测 A。
        self.opponents = [
            OpponentModel(hidden=opponent_hidden,
                          learning_rate=opponent_lr, device=self.device)
            for _ in range(2)
        ]

    def predict_opponents(self, observations):
        p_b = self.opponents[0].predict(observations[1])
        p_a = self.opponents[1].predict(observations[0])
        return p_b, p_a

    def act(self, joint_state, epsilon=0.0, observations=None) -> int:
        # [26-12-10; 18:15] 有双方观测时走期望最佳回应；没有时退回 maximin。
        if observations is None:
            return super().act(joint_state, epsilon)
        return self.act_with_obs(joint_state, observations, epsilon)

    def act_with_obs(self, joint, observations, epsilon=0.0) -> int:
        if np.random.rand() < epsilon:
            return int(np.random.randint(JOINT_ACTION_COUNT))
        q = self.q_values(joint)
        q_a = q[:JOINT_ACTION_COUNT].reshape(ACTION_COUNT, ACTION_COUNT)
        q_b = q[JOINT_ACTION_COUNT:].reshape(ACTION_COUNT, ACTION_COUNT)
        p_b, p_a = self.predict_opponents(observations)
        action_a = int((q_a @ p_b).argmax())
        action_b = int((p_a @ q_b).argmax())
        return action_a * ACTION_COUNT + action_b

    def actions_for_env(self, env: DuelEnv):
        combo = self.act_with_obs(
            env.joint_state(), env.observations(), 0.0)
        return combo // ACTION_COUNT, combo % ACTION_COUNT

    def observe_opponents(self, observations, actions):
        # observations[1] 是 B 的视角，用来训练“A 的对手模型”。
        self.opponents[0].observe(observations[1], actions[1])
        self.opponents[1].observe(observations[0], actions[0])

    def update_opponents(self, batch_size=64):
        losses = []
        for model in self.opponents:
            loss = model.update(batch_size=batch_size)
            if loss is not None:
                losses.append(loss)
        return float(np.mean(losses)) if losses else None

    def opponent_accuracy(self):
        values = [model.accuracy() for model in self.opponents]
        values = [value for value in values if np.isfinite(value)]
        return float(np.mean(values)) if values else float("nan")

    def q_targets(self, batch):
        """用对手预测分布做期望，替代 DQN-Base 的 maximin TD 目标。"""
        next_q = self.target(batch["next_joint"])
        next_a = next_q[:, :JOINT_ACTION_COUNT].view(
            -1, ACTION_COUNT, ACTION_COUNT)
        next_b = next_q[:, JOINT_ACTION_COUNT:].view(
            -1, ACTION_COUNT, ACTION_COUNT)
        p_b = self.opponents[0].predict_batch(batch["next_obs"][:, 1])
        p_a = self.opponents[1].predict_batch(batch["next_obs"][:, 0])
        value_a = (next_a * p_b[:, None, :]).sum(dim=2).max(dim=1).values
        value_b = (p_a[:, :, None] * next_b).sum(dim=1).max(dim=1).values
        rewards = batch["rewards"]
        dones = batch["done"]
        target_a = rewards[:, 0] + self.gamma * (1.0 - dones) * value_a
        target_b = rewards[:, 1] + self.gamma * (1.0 - dones) * value_b
        return target_a, target_b

    def _payload(self, config=None):
        # [26-12-10; 18:15] 父类的共享键原样保留，只追加旧格式的 opponents。
        payload = super()._payload(config)
        payload["opponents"] = [
            {"hidden": model.hidden, "model": model.network.state_dict()}
            for model in self.opponents
        ]
        return payload

    def load(self, path):
        checkpoint = super().load(path)
        for model, payload in zip(
                self.opponents, checkpoint.get("opponents", [])):
            model.network.load_state_dict(payload["model"])
        return checkpoint
#%% --- 功能：DQN-OM 智能体（结束）---


#%% --- 功能：评估 --- [26-12-10; 18:15]
def evaluate_agent(agent: OMDQNAgent, args, episodes=20,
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
            observations = env.observations()
            if opponent == "heuristic":
                q = agent.q_values(env.joint_state())
                q_a = q[:JOINT_ACTION_COUNT].reshape(
                    ACTION_COUNT, ACTION_COUNT)
                p_b = agent.opponents[0].predict(observations[1])
                action_a = int((q_a @ p_b).argmax())
                action_b = env.heuristic_action(1)
            else:
                combo = agent.act_with_obs(
                    env.joint_state(), observations, 0.0)
                action_a = combo // ACTION_COUNT
                action_b = combo % ACTION_COUNT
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
    print_start("DQN-OM", args, device, results_dir)

    env = make_env(args)
    agent = OMDQNAgent(
        batch_size=args.batch_size, capacity=args.capacity,
        gamma=args.gamma, learning_rate=args.lr, hidden=args.hidden,
        opponent_hidden=args.opponent_hidden, opponent_lr=args.opponent_lr,
        device=device,
    )
    print(f"parameters (Q): {count_parameters(agent.online):,}; "
          f"opponent net: {count_parameters(agent.opponents[0].network):,}")

    prior_step = 0
    if args.resume:
        agent.load(args.resume)
        print(f"[resume] {args.resume} (updates={agent.updates})")
        meta_path = results_dir / "dqn_om_meta.json"
        if meta_path.is_file():
            try:
                prior_step = int(json.loads(
                    meta_path.read_text(encoding="utf-8")
                ).get("global_step", 0))
            except (OSError, ValueError, TypeError):
                prior_step = 0
        if prior_step == 0:
            log_path = results_dir / "dqn_om_log.csv"
            if log_path.is_file():
                with log_path.open(encoding="utf-8-sig", newline="") as file:
                    last = None
                    for last in csv.DictReader(file):
                        pass
                if last and last.get("global_step"):
                    prior_step = int(float(last["global_step"]))
    if args.max_env_steps > 0 and prior_step >= args.max_env_steps:
        print(f"已到 {prior_step} 步，无需继续")
        return results_dir / "dqn_om.pt"

    log_path = results_dir / "dqn_om_log.csv"
    eval_path = results_dir / "dqn_om_eval.csv"
    model_path = results_dir / "dqn_om.pt"
    latest_path = results_dir / "dqn_om_latest.pt"
    best_path = results_dir / "dqn_om_best.pt"
    logger = CSVLogger(log_path, [
        "episode", "score_A", "score_B", "winner", "steps",
        "length_A", "length_B", "body_hit", "head_on", "kills_A", "kills_B",
        "return_A", "return_B", "epsilon", "mean_loss",
        "opponent_loss", "opponent_accuracy", "global_step",
        "episodes_per_second", "elapsed_seconds",
    ], resume=bool(args.resume))
    eval_logger = CSVLogger(eval_path, [
        "episode", "opponent", "win_A", "win_B", "draw",
        "mean_score_A", "mean_score_B", "mean_total", "mean_steps",
        "body_hit", "head_on",
    ], resume=bool(args.resume))
    config = {
        "algorithm": "dqn_om",
        "state_dim": JOINT_STATE_DIM,
        "action_dim": ACTION_COUNT,
        "joint_action_dim": JOINT_ACTION_COUNT,
        "hidden": args.hidden,
        "opponent_hidden": args.opponent_hidden,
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
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(results_dir / "dqn_om_meta.json", config)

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
            opponent_losses = []
            info = env.info()
            epsilon = 0.0
            while not done:
                if (args.max_env_steps > 0
                        and global_step >= args.max_env_steps):
                    truncated = True
                    break
                epsilon = epsilon_at(
                    global_step, args.epsilon_decay_steps, args.epsilon_end)
                combo = agent.act_with_obs(state, observations, epsilon)
                actions = (combo // ACTION_COUNT, combo % ACTION_COUNT)
                result = env.step(actions)
                agent.remember(
                    state, combo, result.rewards, result.joint_state,
                    result.done, observations, result.observations)
                agent.observe_opponents(observations, actions)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                if global_step % args.opponent_update_interval == 0:
                    opponent_loss = agent.update_opponents(
                        batch_size=args.opponent_batch_size)
                    if opponent_loss is not None:
                        opponent_losses.append(opponent_loss)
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
            accuracy = agent.opponent_accuracy()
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
                "opponent_loss": (
                    float(np.mean(opponent_losses))
                    if opponent_losses else None),
                "opponent_accuracy": (
                    accuracy if np.isfinite(accuracy) else None),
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
                    f"opp_acc={row['opponent_accuracy'] if row['opponent_accuracy'] is not None else float('nan'):.3f}",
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
    write_json(results_dir / "dqn_om_meta.json", config)
    print(f"完成：{model_path} | {format_duration(config['seconds'])}")
    return model_path
#%% --- 功能：训练入口（结束）---


#%% --- 功能：命令行 --- [26-12-10; 18:15]
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DQN-OM 训练")
    add_common_args(parser, RESULTS_DIR)
    add_reward_args(parser)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--opponent-hidden", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--opponent-lr", type=float, default=1e-3)
    parser.add_argument("--opponent-batch-size", type=int, default=64)
    parser.add_argument("--opponent-update-interval", type=int, default=4)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--epsilon-decay-steps", type=int, default=30000)
    parser.add_argument("--eval-opponent", choices=["self", "heuristic"],
                        default="self")
    parser.add_argument("--resume", default=None,
                        help="从 dqn_om checkpoint 继续训练")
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

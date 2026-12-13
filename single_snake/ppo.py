# [26-12-10; 18:06] 新建：snake_final 单蛇 PPO（网络 / 智能体 / GAE / 训练 / 评估 / CLI）。
"""单蛇 PPO：Actor-Critic 网络、PPOAgent、GAE、训练循环、评估与命令行。

把 ``single_snake/snake_rl.py`` 的 PPOAgent 与 ``single_snake/train_ppo.py``
的训练循环合并到本文件，只保留单蛇 PPO 相关逻辑。

给双蛇复用的稳定接口（放在文件顶部，签名不再随意改动）：
  - ``ActorCritic(input_dim=STATE_DIM, hidden=128)``：``forward`` 返回
    ``(logits, value)``，输入维度可覆盖（双蛇用 ``input_dim=LOCAL_STATE_DIM``）；
  - ``compute_gae(rewards, values, next_values, dones, gamma, lam)``：
    纯 numpy，返回 ``(advantages, returns)``；
  - ``ppo_update(agent, states, actions, old_log_probs, advantages, returns, ...)``：
    输入是已放到 agent.device 上的张量，返回 loss 统计字典。

checkpoint 兼容旧 ``snake_rl.PPOAgent``：网络权重仍在 ``model_state_dict``
键下，旧 load 只读该键；训练 checkpoint（ppo_snake / ppo_latest / ppo_best）
继续保存 optimizer_state_dict / update / timesteps / best_eval_mean_score，
旧 ``train_ppo.py --resume`` 可续训。

用法：
  python snake_final/single_snake/ppo.py --updates 200 --envs 8
  python snake_final/single_snake/ppo.py --resume snake_final/single_snake/results/ppo_latest.pt --updates 400
  python snake_final/single_snake/ppo.py --evaluate --model snake_final/single_snake/results/ppo_snake.pt
"""

from __future__ import annotations

import argparse
import math
import sys
# [26-12-12; 18:33] 停用冒烟自检后不再使用 tempfile。
# import tempfile
import time
from pathlib import Path

# [26-12-10; 18:06] snake_final/ 提供 common.py，本目录提供 env.py；两种路径都加入
# sys.path，脚本直接运行、被 GUI 以 `from ppo import ...` 导入时都能找到依赖。
_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_PACKAGE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical

from common import (
    ACTION_COUNT,
    CSVLogger,
    atomic_torch_save,
    format_duration,
    load_torch,
    set_seed,
    summarize_single_rows,
    write_json,
)
from env import ENV_CONFIG, STATE_DIM, heuristic_action, make_env

# [26-12-10; 18:06] 默认结果目录与脚本同目录：训练 / 评估在任意 CWD 下都写同一处。
RESULTS_DIR = _PACKAGE_DIR / "results"


#%% --- 功能：Actor-Critic 与 PPO 智能体 --- [26-12-10; 18:06]
class ActorCritic(nn.Module):
    """共享两层特征提取的 actor-critic。

    参数名沿用旧 snake_rl.ActorCritic（features / actor / critic），因此旧
    ``ppo_snake.pt`` 的 state_dict 可以直接 load；input_dim 可被双蛇覆盖。
    """

    def __init__(self, input_dim=STATE_DIM, hidden=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, ACTION_COUNT)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, states):
        features = self.features(states)
        return self.actor(features), self.critic(features).squeeze(-1)


class PPOAgent:
    """PPO 智能体：策略采样、价值估计、动作评估与存取。"""

    def __init__(
        self,
        hidden=128,
        learning_rate=3e-4,
        device=None,
        input_dim=STATE_DIM,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hidden = int(hidden)
        self.input_dim = int(input_dim)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_ratio = float(clip_ratio)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.network = ActorCritic(
            input_dim=self.input_dim, hidden=self.hidden).to(self.device)
        self.optimizer = optim.Adam(
            self.network.parameters(), lr=self.learning_rate)
        self.updates = 0

    def select_action(self, state, deterministic=False):
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.network(state_tensor)
            distribution = Categorical(logits=logits)
            # 训练时从策略分布采样；评估时可强制选择最大概率动作。
            action = (
                torch.argmax(logits, dim=-1)
                if deterministic else distribution.sample()
            )
            log_prob = distribution.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def act(self, state, deterministic=True):
        """与旧接口一致：默认确定性动作，返回动作下标。"""
        return self.select_action(state, deterministic)[0]

    def evaluate_actions(self, states, actions):
        logits, values = self.network(states)
        distribution = Categorical(logits=logits)
        return (
            distribution.log_prob(actions),
            values,
            distribution.entropy(),
        )

    def save(self, path):
        """与旧 snake_rl.PPOAgent 兼容的 checkpoint（model_state_dict 键）。"""
        atomic_torch_save({
            "algorithm": "PPO",
            "state_dim": STATE_DIM,
            "action_dim": ACTION_COUNT,
            "model_state_dict": self.network.state_dict(),
            "config": {
                "hidden": self.hidden,
                "input_dim": self.input_dim,
                "learning_rate": self.learning_rate,
            },
        }, path)

    def load(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"找不到 PPO 模型：{path}")
        checkpoint = load_torch(path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        config = checkpoint.get("config") or {}
        hidden = int(checkpoint.get("hidden", config.get("hidden", self.hidden)))
        input_dim = int(
            checkpoint.get("state_dim", config.get("input_dim", self.input_dim)))
        if hidden != self.hidden or input_dim != self.input_dim:
            self.hidden = hidden
            self.input_dim = input_dim
            self.network = ActorCritic(
                input_dim=input_dim, hidden=hidden).to(self.device)
            self.optimizer = optim.Adam(
                self.network.parameters(), lr=self.learning_rate)
        self.network.load_state_dict(state_dict)
        self.network.eval()
        return checkpoint
#%% --- 功能：Actor-Critic 与 PPO 智能体（结束）---


#%% --- 功能：GAE 与 PPO 裁剪更新 --- [26-12-10; 18:06]
def _tensor(array, device):
    return torch.as_tensor(
        np.asarray(array), dtype=torch.float32, device=device)


def compute_gae(rewards, values, next_values, dones, gamma=0.99, lam=0.95):
    """广义优势估计；输入为一维序列，返回 (advantages, returns)。"""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    advantages = np.zeros_like(rewards)
    last = 0.0
    for index in reversed(range(len(rewards))):
        delta = (rewards[index]
                 + gamma * next_values[index] * (1.0 - dones[index])
                 - values[index])
        last = delta + gamma * lam * (1.0 - dones[index]) * last
        advantages[index] = last
    return advantages, advantages + values


def ppo_update(
    agent,
    states,
    actions,
    old_log_probs,
    advantages,
    returns,
    ppo_epochs=10,
    minibatch_size=256,
    clip_ratio=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    value_clip=0.2,
    max_grad_norm=0.5,
    target_kl=0.03,
):
    """PPO 裁剪更新（含价值裁剪与 KL 早停），返回 loss 统计。

    输入张量需已放在 ``agent.device`` 上；双蛇可把两条蛇的样本摊平成同样的
    1-D batch 后复用。
    """
    device = agent.device
    states = states.reshape(-1, states.shape[-1])
    actions = actions.reshape(-1)
    old_log_probs = old_log_probs.reshape(-1)
    # [26-12-10; 18:06] 旧价值由 returns - advantages 精确还原，不必再做一次前向。
    old_values = returns.reshape(-1) - advantages.reshape(-1)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    # 整段轨迹先标准化一次，保证各 minibatch 的尺度一致。
    advantages = (
        advantages - advantages.mean()) / (advantages.std() + 1e-8)

    total = states.shape[0]
    policy_losses, value_losses, entropies = [], [], []
    approx_kls, clip_fractions = [], []
    early_stopped = False

    for _epoch in range(int(ppo_epochs)):
        permutation = torch.randperm(total, device=device)
        for start in range(0, total, int(minibatch_size)):
            index = permutation[start:start + int(minibatch_size)]
            new_log_probs, values, entropy = agent.evaluate_actions(
                states[index], actions[index])
            # 新旧策略的对数概率比，裁剪后限制单次更新幅度。
            log_ratio = new_log_probs - old_log_probs[index]
            ratio = log_ratio.exp()
            batch_advantages = advantages[index]
            batch_advantages = (
                batch_advantages - batch_advantages.mean()
            ) / (batch_advantages.std() + 1e-8)
            unclipped = ratio * batch_advantages
            clipped = torch.clamp(
                ratio, 1.0 - clip_ratio, 1.0 + clip_ratio
            ) * batch_advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()

            if value_clip > 0:
                clipped_values = old_values[index] + torch.clamp(
                    values - old_values[index], -value_clip, value_clip)
                value_loss = 0.5 * torch.maximum(
                    (values - returns[index]).pow(2),
                    (clipped_values - returns[index]).pow(2),
                ).mean()
            else:
                value_loss = 0.5 * (values - returns[index]).pow(2).mean()

            entropy_mean = entropy.mean()
            loss = (
                policy_loss
                + value_coef * value_loss
                - entropy_coef * entropy_mean
            )
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                agent.network.parameters(), max_grad_norm)
            agent.optimizer.step()

            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropies.append(float(entropy_mean.item()))
            approx_kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))
            clip_fractions.append(float(
                ((ratio - 1.0).abs() > clip_ratio).float().mean().item()))

        # KL 超过阈值说明这一步的分布已经改得太多，继续更新只会把策略带偏。
        if target_kl and float(np.mean(approx_kls)) > target_kl:
            early_stopped = True
            break

    agent.updates += 1
    return {
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropies)),
        "approx_kl": float(np.mean(approx_kls)),
        "clip_fraction": float(np.mean(clip_fractions)),
        "updates": len(policy_losses),
        "early_stopped": early_stopped,
    }
#%% --- 功能：GAE 与 PPO 裁剪更新（结束）---


#%% --- 功能：并行采样 rollout --- [26-12-10; 18:06]
def collect_rollout(envs, states, agent, rollout_steps, gamma, gae_lambda):
    """在 n_envs 个环境上各走 rollout_steps 步，返回 GAE 所需的整段轨迹。

    关键点：done 的那一步只把 done 记成 1，下一状态用 reset() 后的新局状态。
    计算 GAE 时用 (1 - done) 切断跨局的价值传播，避免把上一局的回报带进新局。
    """
    n_envs = len(envs)
    device = agent.device
    state_buffer, action_buffer, log_prob_buffer = [], [], []
    value_buffer, reward_buffer, done_buffer = [], [], []
    episode_scores, episode_lengths, episode_returns = [], [], []
    running_return = np.zeros(n_envs, dtype=np.float64)

    for _ in range(int(rollout_steps)):
        state_tensor = _tensor(states, device)
        with torch.no_grad():
            logits, values = agent.network(state_tensor)
            distribution = Categorical(logits=logits)
            # on-policy：动作必须来自当前策略。
            actions = distribution.sample()
            log_probs = distribution.log_prob(actions)

        next_states = np.empty_like(states)
        rewards = np.zeros(n_envs, dtype=np.float32)
        dones = np.zeros(n_envs, dtype=np.float32)
        for index, env in enumerate(envs):
            result = env.step(int(actions[index].item()))
            rewards[index] = float(result.reward)
            running_return[index] += float(result.reward)
            if result.done:
                dones[index] = 1.0
                episode_scores.append(int(result.info["score"]))
                episode_lengths.append(int(result.info["length"]))
                episode_returns.append(float(running_return[index]))
                running_return[index] = 0.0
                next_states[index] = env.reset()
            else:
                next_states[index] = result.state

        state_buffer.append(states.copy())
        action_buffer.append(actions.cpu().numpy())
        log_prob_buffer.append(log_probs.cpu().numpy())
        value_buffer.append(values.cpu().numpy())
        reward_buffer.append(rewards)
        done_buffer.append(dones)
        states = next_states

    states_t = _tensor(np.asarray(state_buffer), device)
    actions_t = torch.as_tensor(
        np.asarray(action_buffer), dtype=torch.long, device=device)
    old_log_probs_t = _tensor(np.asarray(log_prob_buffer), device)
    values_t = _tensor(np.asarray(value_buffer), device)

    # 轨迹末尾的真实价值，作为 GAE 的 bootstrap 起点。
    with torch.no_grad():
        _, last_values = agent.network(_tensor(states, device))

    rewards_np = np.asarray(reward_buffer, dtype=np.float32)
    values_np = np.asarray(value_buffer, dtype=np.float32)
    dones_np = np.asarray(done_buffer, dtype=np.float32)
    next_values_np = np.concatenate(
        [values_np[1:], last_values.cpu().numpy()[None]], axis=0)
    advantages_np = np.zeros_like(rewards_np)
    returns_np = np.zeros_like(rewards_np)
    for index in range(n_envs):
        advantages_np[:, index], returns_np[:, index] = compute_gae(
            rewards_np[:, index], values_np[:, index],
            next_values_np[:, index], dones_np[:, index],
            gamma=gamma, lam=gae_lambda)

    return {
        "states": states_t,
        "actions": actions_t,
        "old_log_probs": old_log_probs_t,
        "values": values_t,
        "advantages": torch.as_tensor(
            advantages_np, dtype=torch.float32, device=device),
        "returns": torch.as_tensor(
            returns_np, dtype=torch.float32, device=device),
        "scores": episode_scores,
        "lengths": episode_lengths,
        "episode_returns": episode_returns,
        "final_states": states,
    }
#%% --- 功能：并行采样 rollout（结束）---


#%% --- 功能：评估与 checkpoint --- [26-12-10; 18:06]
def _run_policy(env, episodes, policy):
    """按 policy(state, env) 跑若干局，返回每局明细。"""
    rows = []
    for episode in range(1, int(episodes) + 1):
        state = env.reset()
        done = False
        total_reward = 0.0
        info = env.info()
        while not done:
            action = int(policy(state, env))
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
            "return": total_reward,
        })
    return rows


def evaluate_agent(agent, episodes=100, seed=4321, env_overrides=None):
    """确定性策略评估，返回与 DQN 对比用的统一口径统计。"""
    env = make_env(seed=seed, **(env_overrides or {}))
    rows = _run_policy(
        env, episodes,
        lambda state, _env: agent.act(state, deterministic=True))
    summary = summarize_single_rows(rows)
    summary["seed"] = int(seed)
    return summary


def evaluate(
    model_path=None,
    episodes=100,
    seed=4321,
    results_dir=RESULTS_DIR,
    device=None,
):
    """加载 PPO checkpoint，和 random / heuristic 基线一起评估并落盘。

    文件名与旧 snake_rl.evaluate 一致：ppo_evaluation_results.csv /
    ppo_evaluation_summary.json；JSON 仍是 {policy: {mean_score, std_score, ...}}，
    保持 analyze_results.py 兼容。
    """
    agent = PPOAgent(device=device)
    agent.load(model_path or (RESULTS_DIR / "ppo_snake.pt"))

    env = make_env(seed=seed)
    rng = np.random.default_rng(seed)
    policies = {
        "random": lambda _state, _env: int(rng.integers(0, ACTION_COUNT)),
        "heuristic": lambda _state, env_: heuristic_action(env_),
        "ppo": lambda state, _env: agent.act(state, deterministic=True),
    }

    all_rows = []
    summary = {}
    for name, policy in policies.items():
        rows = _run_policy(env, episodes, policy)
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
        output_dir / "ppo_evaluation_results.csv",
        ["policy", "episode", "score", "steps", "final_length"],
    )
    try:
        for row in all_rows:
            logger.log(dict(zip(
                ["policy", "episode", "score", "steps", "final_length"],
                row)))
    finally:
        logger.close()
    write_json(output_dir / "ppo_evaluation_summary.json", summary)
    print(f"评估明细：{output_dir / 'ppo_evaluation_results.csv'}")
    return summary


def save_checkpoint(path, agent, update, timesteps, best_eval, hyper, env_config):
    """保存带优化器状态的训练 checkpoint（旧 train_ppo.py 的键全保留）。"""
    atomic_torch_save({
        "algorithm": "PPO",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_COUNT,
        "model_state_dict": agent.network.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "update": int(update),
        "timesteps": int(timesteps),
        "best_eval_mean_score": float(best_eval),
        "hyperparameters": hyper,
        "env_config": env_config,
    }, path)
#%% --- 功能：评估与 checkpoint（结束）---


#%% --- 功能：PPO 主训练循环 --- [26-12-10; 18:06]
def train_ppo(
    updates=200,
    rollout_steps=512,
    n_envs=8,
    ppo_epochs=10,
    minibatch_size=256,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_ratio=0.2,
    entropy_coef=0.01,
    entropy_coef_end=0.003,
    value_coef=0.5,
    value_clip=0.2,
    max_grad_norm=0.5,
    target_kl=0.03,
    seed=2026,
    results_dir=RESULTS_DIR,
    save_interval=25,
    eval_interval=10,
    eval_episodes=3,
    device=None,
    env_overrides=None,
    resume=None,
    hidden=128,
    verbose=True,
):
    """PPO 主训练循环：并行 rollout → GAE → 裁剪更新 → 定期评估 / 保存。

    模型文件名保持 ppo_snake.pt / ppo_latest.pt / ppo_best.pt；日志列名与旧
    ppo_training_log.csv 一致。
    """
    env_overrides = dict(env_overrides or {})
    if rollout_steps * n_envs < minibatch_size:
        raise ValueError("rollout_steps × n_envs 必须不小于 minibatch_size")
    set_seed(seed)
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    envs = [
        make_env(seed=seed + index, **env_overrides)
        for index in range(n_envs)
    ]
    states = np.stack([env.reset() for env in envs])
    agent = PPOAgent(
        hidden=hidden,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_ratio=clip_ratio,
        entropy_coef=entropy_coef,
        value_coef=value_coef,
        device=device,
    )

    hyper = {
        "updates": updates,
        "rollout_steps": rollout_steps,
        "n_envs": n_envs,
        "ppo_epochs": ppo_epochs,
        "minibatch_size": minibatch_size,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_ratio": clip_ratio,
        "entropy_coef": entropy_coef,
        "entropy_coef_end": entropy_coef_end,
        "value_coef": value_coef,
        "value_clip": value_clip,
        "max_grad_norm": max_grad_norm,
        "target_kl": target_kl,
        "hidden": hidden,
        "seed": seed,
    }

    start_update = 0
    total_timesteps = 0
    best_eval = -math.inf
    if resume:
        resume_path = Path(resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"找不到要续训的 checkpoint：{resume_path}")
        checkpoint = load_torch(resume_path, map_location=agent.device)
        agent.network.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_update = int(checkpoint.get("update", 0))
        total_timesteps = int(checkpoint.get("timesteps", 0))
        best_eval = float(checkpoint.get("best_eval_mean_score", -math.inf))
        if verbose:
            print(f"从 {resume_path} 续训：update={start_update}，"
                  f"timesteps={total_timesteps}")

    log_path = output_dir / "ppo_training_log.csv"
    logger = CSVLogger(log_path, [
        "update", "timesteps", "episodes_finished", "mean_score",
        "max_score", "mean_length", "policy_loss", "value_loss",
        "entropy", "approx_kl", "clip_fraction", "learning_rate",
        "eval_mean_score", "eval_max_score", "eval_mean_length",
        "seconds",
    ], resume=bool(resume and log_path.exists()))

    if verbose:
        print(f"环境配置：{env_overrides or '使用 env.ENV_CONFIG 默认值'}")
        print(f"设备：{agent.device}；状态维度：{STATE_DIM}；"
              f"并行环境：{n_envs}")
        print(f"每次 update 采样 {rollout_steps}×{n_envs}="
              f"{rollout_steps * n_envs} 步，共 {updates} 次 update")

    start_time = time.perf_counter()
    last_stats = {"policy_loss": float("nan"), "value_loss": float("nan")}
    last_eval = None
    # [26-12-10; 18:08] 修复：续训时若本次 update 数为 0，收尾保存应沿用 checkpoint
    # 里的 update，而不是写回 0。
    update = start_update

    try:
        for update in range(start_update + 1, updates + 1):
            progress = (update - 1) / max(1, updates - 1)
            current_lr = learning_rate * (1.0 - 0.8 * progress)
            current_entropy = (
                entropy_coef * (1.0 - progress) + entropy_coef_end * progress)
            for group in agent.optimizer.param_groups:
                group["lr"] = current_lr

            rollout = collect_rollout(
                envs, states, agent, rollout_steps, gamma, gae_lambda)
            states = rollout["final_states"]
            total_timesteps += rollout_steps * n_envs

            last_stats = ppo_update(
                agent,
                rollout["states"],
                rollout["actions"],
                rollout["old_log_probs"],
                rollout["advantages"],
                rollout["returns"],
                ppo_epochs=ppo_epochs,
                minibatch_size=minibatch_size,
                clip_ratio=clip_ratio,
                value_coef=value_coef,
                entropy_coef=current_entropy,
                value_clip=value_clip,
                max_grad_norm=max_grad_norm,
                target_kl=target_kl,
            )

            scores = rollout["scores"]
            mean_score = float(np.mean(scores)) if scores else float("nan")
            max_score = int(np.max(scores)) if scores else 0
            mean_length = (
                float(np.mean(rollout["lengths"]))
                if rollout["lengths"] else float("nan"))

            eval_row = ["", "", ""]
            if eval_interval and update % eval_interval == 0:
                last_eval = evaluate_agent(
                    agent, eval_episodes, seed + 10007, env_overrides)
                eval_row = [
                    last_eval["mean_score"],
                    last_eval["max_score"],
                    last_eval["mean_length"],
                ]
                if last_eval["mean_score"] > best_eval:
                    best_eval = last_eval["mean_score"]
                    save_checkpoint(
                        output_dir / "ppo_best.pt", agent, update,
                        total_timesteps, best_eval, hyper, env_overrides)

            elapsed = time.perf_counter() - start_time
            logger.log({
                "update": update,
                "timesteps": total_timesteps,
                "episodes_finished": len(scores),
                "mean_score": mean_score,
                "max_score": max_score,
                "mean_length": mean_length,
                "policy_loss": last_stats["policy_loss"],
                "value_loss": last_stats["value_loss"],
                "entropy": last_stats["entropy"],
                "approx_kl": last_stats["approx_kl"],
                "clip_fraction": last_stats["clip_fraction"],
                "learning_rate": current_lr,
                "eval_mean_score": eval_row[0],
                "eval_max_score": eval_row[1],
                "eval_mean_length": eval_row[2],
                "seconds": elapsed,
            })

            if verbose:
                eval_text = (
                    f"，eval={last_eval['mean_score']:.1f}"
                    if eval_row[0] != "" else "")
                print(
                    f"PPO update={update}/{updates}, steps={total_timesteps}, "
                    f"score={mean_score:.2f}, max={max_score}, "
                    f"policy_loss={last_stats['policy_loss']:.4f}, "
                    f"value_loss={last_stats['value_loss']:.4f}, "
                    f"kl={last_stats['approx_kl']:.4f}{eval_text}")

            if save_interval and update % save_interval == 0:
                save_checkpoint(
                    output_dir / "ppo_latest.pt", agent, update,
                    total_timesteps, best_eval, hyper, env_overrides)
    finally:
        logger.close()

    elapsed = time.perf_counter() - start_time
    model_path = output_dir / "ppo_snake.pt"
    save_checkpoint(
        model_path, agent, update, total_timesteps, best_eval, hyper,
        env_overrides)
    save_checkpoint(
        output_dir / "ppo_latest.pt", agent, update, total_timesteps,
        best_eval, hyper, env_overrides)

    metadata = {
        "algorithm": "PPO",
        "seed": seed,
        "updates": updates,
        "rollout_steps": rollout_steps,
        "n_envs": n_envs,
        "ppo_epochs": ppo_epochs,
        "minibatch_size": minibatch_size,
        "total_timesteps": total_timesteps,
        "seconds": elapsed,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_ratio": clip_ratio,
        "entropy_coef": entropy_coef,
        "entropy_coef_end": entropy_coef_end,
        "value_coef": value_coef,
        "value_clip": value_clip,
        "target_kl": target_kl,
        "hidden": hidden,
        # [26-12-10; 18:08] 修复：未做过评估时 best_eval 是 -inf，common.write_json
        # 禁止 NaN/Infinity，这里写 null 保持元数据可序列化。
        "best_eval_mean_score": best_eval if math.isfinite(best_eval) else None,
        "env_config": {**ENV_CONFIG, **env_overrides},
        "model": str(model_path),
        "log": str(log_path),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    write_json(output_dir / "ppo_training_metadata.json", metadata)
    if verbose:
        print(f"PPO 训练完成：{format_duration(elapsed)}；模型：{model_path}")
        print(f"训练日志：{log_path}")
    return metadata
#%% --- 功能：PPO 主训练循环（结束）---


#%% --- 功能：快速自检（已停用）--- [26-12-12; 18:33]
# [26-12-12; 18:33] 停用冒烟自检：不再维护 smoke 入口，保留代码备查。
# def smoke_test():
#     """两三次小 update，验证环境接口、GAE、裁剪更新和保存都能跑通。"""
#     set_seed(2026)
#     with tempfile.TemporaryDirectory() as directory:
#         metadata = train_ppo(
#             updates=2,
#             rollout_steps=64,
#             n_envs=2,
#             ppo_epochs=2,
#             minibatch_size=32,
#             eval_interval=1,
#             eval_episodes=1,
#             save_interval=10,
#             results_dir=directory,
#             device="cpu",
#             verbose=False,
#         )
#         assert metadata["total_timesteps"] == 2 * 64 * 2
#         assert (Path(directory) / "ppo_snake.pt").exists()
#         assert (Path(directory) / "ppo_training_log.csv").exists()
#         assert math.isfinite(metadata["seconds"])
#     print("PPO smoke test passed.")
#%% --- 功能：快速自检（结束）---


#%% --- 功能：命令行入口 --- [26-12-10; 18:06]
def build_env_overrides(args):
    """只把命令行显式给出的环境参数传给 make_env，其余保持 ENV_CONFIG。"""
    pairs = {
        "deadline_factor": args.deadline_factor,
        "deadline_margin": args.deadline_margin,
        "revisit_extra": args.revisit_extra,
        "revisit_penalty": args.revisit_penalty,
        "max_no_progress": args.max_no_progress,
    }
    return {key: value for key, value in pairs.items() if value is not None}


def build_parser():
    parser = argparse.ArgumentParser(
        description="单蛇 PPO 训练 / 评估（与 DQN 共用同一环境与奖励）")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument(
        "--lr", "--learning-rate", dest="learning_rate",
        type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--entropy-coef-end", type=float, default=0.003)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--value-clip", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    # [26-12-12; 18:33] 停用 --smoke。
    # [26-12-10; 18:06] 新增评估入口；旧训练 CLI 参数全部保留。
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--eval-only-episodes", type=int, default=100)
    # 环境参数覆盖：默认 None，表示完全沿用 ENV_CONFIG（与 DQN 一致）。
    parser.add_argument("--deadline-factor", type=float, default=None)
    parser.add_argument("--deadline-margin", type=int, default=None)
    parser.add_argument("--revisit-extra", type=int, default=None)
    parser.add_argument("--revisit-penalty", type=float, default=None)
    parser.add_argument("--max-no-progress", type=int, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.evaluate:
        evaluate(
            model_path=args.model,
            episodes=args.eval_only_episodes,
            seed=args.seed,
            results_dir=args.results_dir,
            device=args.device,
        )
        return 0

    metadata = train_ppo(
        updates=args.updates,
        rollout_steps=args.rollout_steps,
        n_envs=args.envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_ratio=args.clip_ratio,
        entropy_coef=args.entropy_coef,
        entropy_coef_end=args.entropy_coef_end,
        value_coef=args.value_coef,
        value_clip=args.value_clip,
        target_kl=args.target_kl,
        hidden=args.hidden,
        seed=args.seed,
        results_dir=args.results_dir,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        device=args.device,
        env_overrides=build_env_overrides(args),
        resume=args.resume,
    )
    print(
        f"updates={metadata['updates']} "
        f"timesteps={metadata['total_timesteps']} "
        f"seconds={metadata['seconds']:.1f} "
        f"best_eval={metadata['best_eval_mean_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行入口（结束）---

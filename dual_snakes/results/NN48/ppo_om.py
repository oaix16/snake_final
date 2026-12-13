# [26-12-12; 00:52] 重写：PPO-OM-PB48，48 维 actor 输入（45 观测 + p_opp）。
"""PPO-OM-PB48：把对手动作概率 p_opp 直接拼进 actor 输入。

每个座位：
    48 维 actor 输入 = [自己的 45 维局部观测, p_opp]
    p_opp = softmax(opponent_head(opponent_trunk(o_opp)))

    policy_trunk:   48 -> 128 -> 128 -> policy_head(3) / value_head(1)
    opponent_trunk: 45 -> 128 -> 128 -> opponent_head(3)

A/B 共享同一套 48 维 actor 和 opponent head；旧 45 维 PPO-OM checkpoint
不能加载。PPO/GAE/rollout/评估复用 ppo_base，更新见 ppo_om_update。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

#%% --- 功能：导入与路径 --- [26-12-12; 00:52]
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from common import (
    CSVLogger,
    add_common_args,
    count_parameters,
    format_duration,
    load_torch,
    print_start,
    resolve_device,
    set_seed,
    summarize,
    write_json,
)
from env import ACTION_COUNT, LOCAL_STATE_DIM, add_reward_args, make_env
from ppo_base import (
    PPOAgent,
    collect_rollout,
    compute_gae,
    evaluate_agent as base_evaluate_agent,
)

RESULTS_DIR = _PACKAGE_DIR / "results"
INPUT_DIM = LOCAL_STATE_DIM + ACTION_COUNT  # 48
#%% --- 功能：导入与路径（结束）---


#%% --- 功能：PB48 Actor-Critic --- [26-12-12; 00:52]
class ActorCriticPB48(nn.Module):
    """policy 输入 48 维；opponent head 使用独立的 45 维 trunk。"""

    def __init__(self, input_dim=INPUT_DIM, hidden=128):
        super().__init__()
        if int(input_dim) != INPUT_DIM:
            raise ValueError(f"PB48 policy 输入必须是 {INPUT_DIM}")
        self.policy_trunk = nn.Sequential(
            nn.Linear(INPUT_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, ACTION_COUNT)
        self.value_head = nn.Linear(hidden, 1)
        self.opponent_trunk = nn.Sequential(
            nn.Linear(LOCAL_STATE_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.opponent_head = nn.Linear(hidden, ACTION_COUNT)

    def forward(self, states, context=None):
        if context is None:
            context = torch.zeros(
                (states.shape[0], ACTION_COUNT),
                dtype=states.dtype, device=states.device)
        hidden = self.policy_trunk(torch.cat([states, context], dim=-1))
        return (self.policy_head(hidden),
                self.value_head(hidden).squeeze(-1))

    def opponent_logits(self, opponent_states):
        return self.opponent_head(self.opponent_trunk(opponent_states))
#%% --- 功能：PB48 Actor-Critic（结束）---


#%% --- 功能：PB48 智能体 --- [26-12-12; 00:52]
class PPOOMAgent(PPOAgent):
    """48 维条件 actor + 45 维对手头；复用 PPO-Base 的 rollout/评估/保存。"""

    KIND = "multi_agent_ppo_om"
    network_class = ActorCriticPB48

    def __init__(self, hidden=128, learning_rate=3e-4, device=None):
        super().__init__(hidden=hidden, learning_rate=learning_rate,
                         device=device, input_dim=INPUT_DIM)

    def context_for(self, observation, opponent_observation):
        self.model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(opponent_observation, dtype=np.float32),
                device=self.device).unsqueeze(0)
            probs = torch.softmax(
                self.model.opponent_logits(tensor), dim=1)
        return probs.squeeze(0).cpu().numpy().astype(np.float32)

    def act_with_context(self, observation, context=None,
                         deterministic=False):
        self.model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32),
                device=self.device).unsqueeze(0)
            context_tensor = None
            if context is not None:
                context_tensor = torch.as_tensor(
                    np.asarray(context, dtype=np.float32),
                    device=self.device).unsqueeze(0)
            logits, value = self.model(tensor, context_tensor)
            dist = Categorical(logits=logits)
            action = (logits.argmax(dim=1) if deterministic
                      else dist.sample())
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(value.item())

    def act(self, observation, deterministic=False):
        return self.act_with_context(observation, None, deterministic)

    def actions_for_env(self, env):
        observations = env.observations()
        context_a = self.context_for(observations[0], observations[1])
        context_b = self.context_for(observations[1], observations[0])
        return [
            self.act_with_context(
                observations[0], context_a, deterministic=True)[0],
            self.act_with_context(
                observations[1], context_b, deterministic=True)[0],
        ]

    def load(self, path):
        checkpoint = load_torch(path, map_location=self.device)
        if int(checkpoint.get("input_dim", INPUT_DIM)) != INPUT_DIM:
            raise ValueError(
                "PPO-OM-PB48 需要 48 维 checkpoint；旧 45 维 PPO-OM "
                "请使用 backup 中的原版")
        hidden = int(checkpoint.get("hidden", self.hidden))
        if hidden != self.hidden:
            self.hidden = hidden
            self._rebuild()
        self._load_model_state(checkpoint["model"])
        self.updates = int(checkpoint.get("updates", 0))
        # [26-12-12; 02:10] resume 时同时恢复 Adam 状态。
        optimizer_state = checkpoint.get("optimizer")
        if optimizer_state:
            try:
                self.optimizer.load_state_dict(optimizer_state)
            except (ValueError, KeyError):
                print("[resume] optimizer state 不兼容，使用新优化器")
        return checkpoint
#%% --- 功能：PB48 智能体（结束）---


#%% --- 功能：PPO-OM 更新 --- [26-12-12; 00:52]
def ppo_om_update(agent, batch, args):
    def tensor(key, dtype):
        return torch.as_tensor(
            np.asarray(batch[key], dtype=dtype), device=agent.device)

    observations = tensor("obs", np.float32)
    actions = tensor("actions", np.int64)
    old_logp = tensor("logp", np.float32)
    advantages = tensor("advantages", np.float32)
    returns = tensor("returns", np.float32)
    opp_obs = tensor("opp_obs", np.float32)
    opp_actions = tensor("opp_actions", np.int64)
    contexts = tensor("contexts", np.float32)
    advantages = (advantages - advantages.mean()) / (
        advantages.std() + 1e-8)

    total_losses, ce_losses = [], []
    indices = np.arange(len(observations))
    for _ in range(int(args.epochs)):
        np.random.shuffle(indices)
        for start in range(0, len(observations), int(args.minibatch)):
            index = indices[start:start + int(args.minibatch)]
            logits, value = agent.model(
                observations[index], contexts[index])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(actions[index])
            ratio = (logp - old_logp[index]).exp()
            policy_loss = -torch.min(
                ratio * advantages[index],
                torch.clamp(ratio, 1.0 - args.clip,
                            1.0 + args.clip) * advantages[index],
            ).mean()
            value_loss = nn.functional.mse_loss(
                value, returns[index])
            ce_loss = nn.functional.cross_entropy(
                agent.model.opponent_logits(opp_obs[index]),
                opp_actions[index])
            loss = (policy_loss
                    + float(args.value_coef) * value_loss
                    - float(args.entropy_coef) * dist.entropy().mean()
                    + float(args.opponent_coef) * ce_loss)
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
            agent.optimizer.step()
            total_losses.append(float(loss.item()))
            ce_losses.append(float(ce_loss.item()))
    agent.updates += 1
    return (float(np.mean(total_losses)) if total_losses else np.nan,
            float(np.mean(ce_losses)) if ce_losses else np.nan)


def evaluate_agent(agent, args, episodes=20, seed=4321, opponent="self"):
    return base_evaluate_agent(
        agent, args, episodes=episodes, seed=seed, opponent=opponent)
#%% --- 功能：PPO-OM 更新（结束）---


#%% --- 功能：PPO-OM 训练 --- [26-12-12; 00:52]
def train(args) -> Path:
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print_start("PPO-OM-PB48", args, device, results_dir)

    env = make_env(args)
    agent = PPOOMAgent(hidden=args.hidden, learning_rate=args.lr,
                       device=device)
    print(f"parameters: {count_parameters(agent.model):,}")

    paths = {
        "model": results_dir / "ppo_om.pt",
        "latest": results_dir / "ppo_om_latest.pt",
        "best": results_dir / "ppo_om_best.pt",
        "log": results_dir / "ppo_om_log.csv",
        "eval": results_dir / "ppo_om_eval.csv",
        "meta": results_dir / "ppo_om_meta.json",
    }
    prior_episodes = prior_steps = 0
    prior_seconds = 0.0
    best_total = -float("inf")
    if args.resume:
        checkpoint = agent.load(args.resume)
        print(f"[resume] {args.resume} (updates={agent.updates})")
        if paths["meta"].is_file():
            try:
                old = json.loads(paths["meta"].read_text(encoding="utf-8"))
                prior_episodes = int(old.get("total_episodes", 0))
                prior_steps = int(old.get("total_steps", 0))
                prior_seconds = float(old.get("total_seconds",
                                              old.get("seconds", 0.0)))
                best_total = float(old.get("best_eval_total") or -float("inf"))
            except (OSError, ValueError, TypeError):
                pass
    start_update = int(agent.updates) + 1
    if start_update > int(args.updates):
        print(f"已是 {agent.updates} updates，无需继续")
        return paths["latest"]
    logger = CSVLogger(paths["log"], [
        "update", "episodes", "steps", "score_A", "score_B", "winner",
        "mean_total", "body_hit", "head_on", "loss", "opponent_loss",
        "opponent_accuracy", "episodes_per_second", "elapsed_seconds",
    ], resume=bool(args.resume))
    eval_logger = CSVLogger(paths["eval"], [
        "update", "opponent", "win_A", "win_B", "draw",
        "mean_score_A", "mean_score_B", "mean_total", "mean_steps",
        "body_hit", "head_on",
    ], resume=bool(args.resume))
    config = {
        "algorithm": "ppo_om",
        "input_dim": INPUT_DIM,
        "state_dim": LOCAL_STATE_DIM,
        "action_dim": ACTION_COUNT,
        "hidden": args.hidden,
        "lr": args.lr,
        "rollout_steps": args.rollout_steps,
        "epochs": args.epochs,
        "minibatch": args.minibatch,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip": args.clip,
        "opponent_coef": args.opponent_coef,
        "conditioned_input": "concat(obs,p_opp)",
        "seed": args.seed,
        "updates": args.updates,
        "resume": args.resume,
        "resume_from_update": int(agent.updates),
        "prior_seconds": prior_seconds,
        "prior_episodes": prior_episodes,
        "prior_steps": prior_steps,
        "alpha": args.alpha,
        "beta": args.beta,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(paths["meta"], config)

    start = time.perf_counter()
    total_episodes = prior_episodes
    total_steps = prior_steps
    pending_rows = []
    try:
        for update in range(start_update, int(args.updates) + 1):
            buffers, episode_rows, steps, episodes = collect_rollout(
                agent, env, args.rollout_steps, args.reward_scale)
            pending_rows.extend(episode_rows)
            total_episodes += episodes
            total_steps += steps

            batch = {
                "obs": [], "actions": [], "logp": [],
                "advantages": [], "returns": [],
                "opp_obs": [], "opp_actions": [], "contexts": [],
            }
            for index in (0, 1):
                advantages, returns = compute_gae(
                    buffers["rewards"][index], buffers["values"][index],
                    buffers["next_values"][index], buffers["dones"][index],
                    gamma=args.gamma, lam=args.gae_lambda)
                batch["obs"].extend(buffers["obs"][index])
                batch["actions"].extend(buffers["actions"][index])
                batch["logp"].extend(buffers["logp"][index])
                batch["advantages"].extend(advantages.tolist())
                batch["returns"].extend(returns.tolist())
                batch["contexts"].extend(buffers["contexts"][index])
                # 角色互换：A 的对手是 B，B 的对手是 A。
                batch["opp_obs"].extend(buffers["obs"][1 - index])
                batch["opp_actions"].extend(
                    buffers["actions"][1 - index])

            loss, opponent_loss = ppo_om_update(agent, batch, args)
            with torch.no_grad():
                opp_obs = torch.as_tensor(
                    np.asarray(batch["opp_obs"], dtype=np.float32),
                    device=device)
                opp_act = torch.as_tensor(
                    np.asarray(batch["opp_actions"], dtype=np.int64),
                    device=device)
                pred = agent.model.opponent_logits(opp_obs).argmax(dim=1)
                accuracy = float((pred == opp_act).float().mean().item())

            elapsed = time.perf_counter() - start
            summary = summarize(pending_rows)
            row = {
                "update": update,
                "episodes": total_episodes,
                "steps": total_steps,
                "score_A": summary.get("mean_score_A", 0.0),
                "score_B": summary.get("mean_score_B", 0.0),
                "winner": (
                    "A" if summary.get("win_A", 0) > summary.get("win_B", 0)
                    else "B" if summary.get("win_B", 0)
                    > summary.get("win_A", 0) else "draw"),
                "mean_total": summary.get("mean_total", 0.0),
                "body_hit": summary.get("body_hit", 0.0),
                "head_on": summary.get("head_on", 0.0),
                "loss": loss,
                "opponent_loss": (
                    opponent_loss if np.isfinite(opponent_loss) else None),
                "opponent_accuracy": accuracy,
                "episodes_per_second": total_episodes / max(1e-6, elapsed),
                "elapsed_seconds": elapsed,
            }
            logger.log(row)
            pending_rows = []
            if update % args.log_every == 0 or update == args.updates:
                print(
                    f"[update {update:>4}/{args.updates}] "
                    f"episodes={total_episodes:>5} steps={total_steps:>7} "
                    f"A {row['score_A']:.1f} : B {row['score_B']:.1f} "
                    f"loss={loss:.4f} ce={opponent_loss:.4f} "
                    f"opp_acc={accuracy:.3f} ({elapsed:.1f}s)",
                    flush=True)

            if args.eval_every > 0 and update % args.eval_every == 0:
                eval_summary = evaluate_agent(
                    agent, args, episodes=args.eval_episodes,
                    seed=args.seed + 10000, opponent=args.eval_opponent)
                eval_logger.log({"update": update, **eval_summary})
                if eval_summary["mean_total"] > best_total:
                    best_total = eval_summary["mean_total"]
                    agent.save(paths["best"], config)
            if args.save_every > 0 and update % args.save_every == 0:
                agent.save(paths["latest"], config)
            if args.episodes > 0 and total_episodes >= args.episodes:
                break
    finally:
        logger.close()
        eval_logger.close()

    agent.save(paths["model"], config)
    agent.save(paths["latest"], config)
    config["seconds"] = time.perf_counter() - start
    config["total_seconds"] = prior_seconds + config["seconds"]
    config["total_episodes"] = total_episodes
    config["total_steps"] = total_steps
    config["best_eval_total"] = (
        best_total if np.isfinite(best_total) else None)
    write_json(paths["meta"], config)
    print(f"完成：{paths['model']} | "
          f"{format_duration(config['seconds'])}")
    return paths["model"]
#%% --- 功能：PPO-OM 训练（结束）---


#%% --- 功能：命令行 --- [26-12-12; 00:52]
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PPO-OM-PB48 训练")
    add_common_args(parser, RESULTS_DIR, default_episodes=0)
    add_reward_args(parser)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--opponent-coef", type=float, default=0.2)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--eval-opponent", choices=["self", "heuristic"],
                        default="self")
    parser.add_argument("--resume", default=None,
                        help="从 ppo_om checkpoint 继续训练到 --updates")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行（结束）---

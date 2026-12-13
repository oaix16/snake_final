# [26-12-10; 18:15] 新建：snake_final 双蛇 PPO-OM（IPPO + 对手动作预测辅助头）。
"""PPO-OM：在 PPO-Base 的共享 trunk 上加对手动作预测头，并用 p_opp 条件化策略。

    L = L_PPO + lambda * CrossEntropy(opp_logits, 对方实际动作)

对手头是监督学习；它和策略头共享 trunk。条件策略在 policy logits 上加
``cond_weight(p_opp)`` 的零初始化偏置：旧 checkpoint 的 cond_weight 不存在时
按 0 初始化，因此旧模型加载后行为与旧 PPO-OM 完全一致；新训练会学习该条件层。
p_opp 用 detach 后的对手概率，rollout 时保存，保证 PPO ratio 一致。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

#%% --- 功能：导入与路径 --- [26-12-10; 18:15]
# [26-12-10; 18:15] 同时加入 snake_final/ 与 dual_snakes/；ppo_base 负责处理
# 单蛇 ppo.py 与双蛇 env.py 的模块名冲突，并恢复双蛇 env。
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
    print_start,
    resolve_device,
    set_seed,
    summarize,
    winner_of,
    write_json,
)
from env import ACTION_COUNT, LOCAL_STATE_DIM, add_reward_args, make_env
from ppo_base import (
    RESULTS_DIR,
    ActorCritic,
    PPOAgent,
    collect_rollout,
    compute_gae,
)
from ppo_base import evaluate_agent as base_evaluate_agent
#%% --- 功能：导入与路径（结束）---


#%% --- 功能：带对手头的 Actor-Critic --- [26-12-10; 18:15]
class ActorCriticOM(ActorCritic):
    """共享 trunk 的 actor-critic，额外输出对手动作 logits。"""

    def __init__(self, input_dim=LOCAL_STATE_DIM, hidden=128):
        super().__init__(input_dim=input_dim, hidden=hidden)
        self.opponent_head = nn.Linear(hidden, ACTION_COUNT)
        # [26-12-11; 15:43] 条件层：p_opp (3) -> policy logits 的加法偏置。
        # 零初始化时与旧 PPO-OM 完全等价，便于兼容旧 checkpoint。
        self.cond_weight = nn.Linear(ACTION_COUNT, ACTION_COUNT)
        nn.init.zeros_(self.cond_weight.weight)
        nn.init.zeros_(self.cond_weight.bias)

    def forward(self, states, context=None):
        hidden = self.trunk(states)
        logits = self.policy_head(hidden)
        if context is not None:
            logits = logits + self.cond_weight(context)
        return logits, self.value_head(hidden).squeeze(-1)

    def opponent_logits(self, states):
        return self.opponent_head(self.trunk(states))
#%% --- 功能：带对手头的 Actor-Critic（结束）---


#%% --- 功能：PPO-OM 智能体 --- [26-12-10; 18:15]
# [26-12-10; 18:50] 对手头 CE 与 PPO 损失在同一次反传中更新，与旧版 PPO-OM 一致。
class PPOOMAgent(PPOAgent):
    """在 PPOAgent 上加对手预测头与条件策略；保存/加载沿用父类格式。"""

    KIND = "multi_agent_ppo_om"
    network_class = ActorCriticOM

    def _rebuild(self):
        super()._rebuild()

    def context_for(self, observation, opponent_observation):
        """用对方观测预测其动作分布；detach 后作为 policy 的 context。"""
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

    def _load_model_state(self, state):
        # 旧 PPO-OM checkpoint 没有 cond_weight；零初始化后 strict=False 兼容。
        missing = [key for key in self.model.state_dict() if key not in state]
        allowed = {"cond_weight.weight", "cond_weight.bias"}
        if missing and set(missing) <= allowed:
            self.model.load_state_dict(state, strict=False)
        else:
            self.model.load_state_dict(state)

#%% --- 功能：PPO-OM 智能体（结束）---


#%% --- 功能：PPO-OM 更新与训练 --- [26-12-10; 18:15]
def ppo_om_update(agent: PPOOMAgent, batch, args):
    observations = torch.as_tensor(
        np.asarray(batch["obs"], dtype=np.float32), device=agent.device)
    actions = torch.as_tensor(
        np.asarray(batch["actions"], dtype=np.int64), device=agent.device)
    old_logp = torch.as_tensor(
        np.asarray(batch["logp"], dtype=np.float32), device=agent.device)
    advantages = torch.as_tensor(
        np.asarray(batch["advantages"], dtype=np.float32),
        device=agent.device)
    returns = torch.as_tensor(
        np.asarray(batch["returns"], dtype=np.float32), device=agent.device)
    opp_obs = torch.as_tensor(
        np.asarray(batch["opp_obs"], dtype=np.float32), device=agent.device)
    opp_actions = torch.as_tensor(
        np.asarray(batch["opp_actions"], dtype=np.int64), device=agent.device)
    contexts = torch.as_tensor(
        np.asarray(batch["contexts"], dtype=np.float32),
        device=agent.device)
    advantages = (advantages - advantages.mean()) / (
        advantages.std() + 1e-8)

    count = len(observations)
    indices = np.arange(count)
    total_losses = []
    ce_losses = []
    for _ in range(int(args.epochs)):
        np.random.shuffle(indices)
        for start in range(0, count, int(args.minibatch)):
            index = indices[start:start + int(args.minibatch)]
            obs = observations[index]
            act = actions[index]
            old = old_logp[index]
            adv = advantages[index]
            ret = returns[index]
            opp_o = opp_obs[index]
            opp_a = opp_actions[index]
            context = contexts[index]

            logits, value = agent.model(obs, context)
            dist = Categorical(logits=logits)
            logp = dist.log_prob(act)
            ratio = (logp - old).exp()
            policy_loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv,
            ).mean()
            value_loss = nn.functional.mse_loss(value, ret)
            entropy = dist.entropy().mean()
            ce_loss = nn.functional.cross_entropy(
                agent.model.opponent_logits(opp_o), opp_a)
            loss = (policy_loss
                    + float(args.value_coef) * value_loss
                    - float(args.entropy_coef) * entropy
                    + float(args.opponent_coef) * ce_loss)
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
            agent.optimizer.step()
            total_losses.append(float(loss.item()))
            ce_losses.append(float(ce_loss.item()))
    agent.updates += 1
    return (float(np.mean(total_losses)) if total_losses else float("nan"),
            float(np.mean(ce_losses)) if ce_losses else float("nan"))


def train(args) -> Path:
    set_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print_start("PPO-OM", args, device, results_dir)

    env = make_env(args)
    agent = PPOOMAgent(hidden=args.hidden, learning_rate=args.lr,
                       device=device)
    print(f"parameters: {count_parameters(agent.model):,}")

    log_path = results_dir / "ppo_om_log.csv"
    eval_path = results_dir / "ppo_om_eval.csv"
    model_path = results_dir / "ppo_om.pt"
    latest_path = results_dir / "ppo_om_latest.pt"
    best_path = results_dir / "ppo_om_best.pt"
    logger = CSVLogger(log_path, [
        "update", "episodes", "steps", "score_A", "score_B", "winner",
        "mean_total", "body_hit", "head_on", "loss", "opponent_loss",
        "opponent_accuracy", "episodes_per_second", "elapsed_seconds",
    ])
    eval_logger = CSVLogger(eval_path, [
        "update", "opponent", "win_A", "win_B", "draw",
        "mean_score_A", "mean_score_B", "mean_total", "mean_steps",
        "body_hit", "head_on",
    ])
    config = {
        "algorithm": "ppo_om",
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
        # [26-12-11; 15:43] 新 checkpoint 记录条件策略；旧 checkpoint 兼容加载。
        "conditioned": True,
        "seed": args.seed,
        "updates": args.updates,
        "alpha": args.alpha,
        "beta": args.beta,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(results_dir / "ppo_om_meta.json", config)

    start = time.perf_counter()
    total_episodes = 0
    total_steps = 0
    best_total = -float("inf")
    pending_rows = []
    update = 0
    try:
        for update in range(1, int(args.updates) + 1):
            buffers, episode_rows, steps, episodes = collect_rollout(
                agent, env, args.rollout_steps, args.reward_scale)
            pending_rows.extend(episode_rows)
            total_episodes += episodes
            total_steps += steps

            batch = {
                "obs": [], "actions": [], "logp": [], "advantages": [],
                "returns": [], "opp_obs": [], "opp_actions": [],
                # [26-12-11; 15:43] 保存采样时的 p_opp，保证 PPO ratio 一致。
                "contexts": [],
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
                batch["opp_actions"].extend(buffers["actions"][1 - index])

            loss, opponent_loss = ppo_om_update(
                agent, batch, args)
            # 同一批样本上的对手头准确率（只用于日志）。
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
                    else "B" if summary.get("win_B", 0) > summary.get("win_A", 0)
                    else "draw"),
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
                    f"opp_acc={accuracy:.3f}", flush=True)

            if args.eval_every > 0 and update % args.eval_every == 0:
                eval_summary = evaluate_agent(
                    agent, args, episodes=args.eval_episodes,
                    seed=args.seed + 10000, opponent=args.eval_opponent)
                eval_logger.log({"update": update, **eval_summary})
                print(
                    f"[eval @ update {update}] "
                    f"opponent={eval_summary['opponent']} "
                    f"win_A={eval_summary['win_A']:.1%} "
                    f"mean_A={eval_summary['mean_score_A']:.2f} "
                    f"mean_total={eval_summary['mean_total']:.2f}",
                    flush=True)
                if eval_summary["mean_total"] > best_total:
                    best_total = eval_summary["mean_total"]
                    agent.save(best_path, config)

            if args.save_every > 0 and update % args.save_every == 0:
                agent.save(latest_path, config)
            if args.episodes > 0 and total_episodes >= args.episodes:
                break
    finally:
        logger.close()
        eval_logger.close()

    agent.save(model_path, config)
    agent.save(latest_path, config)
    config["seconds"] = time.perf_counter() - start
    config["total_episodes"] = total_episodes
    config["total_steps"] = total_steps
    config["best_eval_total"] = (
        best_total if np.isfinite(best_total) else None)
    write_json(results_dir / "ppo_om_meta.json", config)
    print(f"完成：{model_path} | {format_duration(config['seconds'])}")
    return model_path
#%% --- 功能：PPO-OM 更新与训练（结束）---


#%% --- 功能：评估包装 --- [26-12-10; 18:15]
def evaluate_agent(agent, args, episodes=20, seed=4321, opponent="self"):
    """PPO-OM 的评估与 PPO-Base 完全同口径，只保留独立入口。"""
    return base_evaluate_agent(
        agent, args, episodes=episodes, seed=seed, opponent=opponent)
#%% --- 功能：评估包装（结束）---


#%% --- 功能：命令行 --- [26-12-10; 18:15]
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PPO-OM 训练")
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
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行（结束）---

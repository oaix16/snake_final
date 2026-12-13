# [26-12-10; 18:15] 新建：snake_final 双蛇 PPO-Base（IPPO，45 维观测，3 logits/蛇）。
"""PPO-Base：同时行动双蛇的 IPPO。

每条蛇输出 3 个动作 logits + 1 个 V；两条蛇共享一套参数。
这里不再使用 18 维 Q——PPO 的输出是策略分布参数，不是 joint Q。

复用关系：
- ``ActorCritic`` / ``compute_gae`` 直接来自 ``single_snake/ppo.py``，不复制实现；
  PPO 裁剪更新使用本文件自己的 ``ppo_update``（批量接口与单蛇不同）；
- 旧 ``ppo_base.pt`` 的 state_dict 键是 ``trunk`` / ``policy_head`` /
  ``value_head``，而单蛇是 ``features`` / ``actor`` / ``critic``；因此
  ``ActorCritic`` 只做一层继承包装，删掉单蛇子模块并按旧名字重建同形状层，
  checkpoint 顶层键与张量名/形状保持旧格式。
- 环境、奖励、seed、日志、保存等来自 ``common`` / ``env``。

运行：

    python snake_final/dual_snakes/ppo_base.py --updates 500 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

#%% --- 功能：导入与路径 --- [26-12-10; 18:15]
# [26-12-10; 18:15] snake_final/ 提供 common.py，本目录提供 env.py；
# single_snake/ 提供可复用的 ActorCritic / GAE / PPO 更新。
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
_SINGLE_DIR = _FINAL_DIR / "single_snake"
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical

from common import (
    CSVLogger,
    add_common_args,
    atomic_torch_save,
    count_parameters,
    format_duration,
    load_torch,
    print_start,
    resolve_device,
    set_seed,
    summarize,
    winner_of,
    write_json,
)
# [26-12-10; 18:15] 单蛇 ppo.py 在模块顶层执行 `from env import ...`，而本目录也有
# env.py；如果 sys.modules["env"] 已是双蛇 env，单蛇导入会因缺少 ENV_CONFIG 失败。
# 处理：先确保双蛇 env 已加载；首次导入失败时临时移出 env，让单蛇加载自己的 env，
# 导入完成后恢复双蛇 env。这样两个 env 模块互不污染。
if "env" in sys.modules and not hasattr(sys.modules["env"], "DuelEnv"):
    del sys.modules["env"]
from env import (  # noqa: E402
    ACTION_COUNT,
    LOCAL_STATE_DIM,
    DuelEnv,
    add_reward_args,
    make_env,
    reward_config_from_args,
)
try:
    from single_snake.ppo import (
        ActorCritic as SingleActorCritic,
        compute_gae,
    )
except ImportError:
    _saved_env = sys.modules.pop("env", None)
    try:
        from single_snake.ppo import (
            ActorCritic as SingleActorCritic,
            compute_gae,
        )
    finally:
        sys.modules.pop("env", None)
        if _saved_env is not None:
            sys.modules["env"] = _saved_env
        if str(_SINGLE_DIR) in sys.path:
            sys.path.remove(str(_SINGLE_DIR))
else:
    if str(_SINGLE_DIR) in sys.path:
        sys.path.remove(str(_SINGLE_DIR))

RESULTS_DIR = _PACKAGE_DIR / "results"
#%% --- 功能：导入与路径（结束）---


#%% --- 功能：兼容旧键名的 Actor-Critic --- [26-12-10; 18:15]
class ActorCritic(SingleActorCritic):
    """复用单蛇 ActorCritic 的实现，只保留旧双蛇 checkpoint 的子模块名。"""

    def __init__(self, input_dim=LOCAL_STATE_DIM, hidden=128):
        super().__init__(input_dim=input_dim, hidden=hidden)
        # [26-12-10; 18:15] 旧 ppo_base.pt 的键是 trunk/policy_head/value_head；
        # 删除单蛇的 features/actor/critic，按旧名字重建同形状层。
        del self.features, self.actor, self.critic
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, ACTION_COUNT)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, states):
        hidden = self.trunk(states)
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)
#%% --- 功能：兼容旧键名的 Actor-Critic（结束）---


#%% --- 功能：PPO 智能体 --- [26-12-10; 18:15]
class PPOAgent:
    """IPPO 智能体：共享 trunk 的 actor-critic + 存取。"""

    KIND = "multi_agent_ppo_base"
    network_class = ActorCritic

    def __init__(self, hidden=128, learning_rate=3e-4, device=None,
                 input_dim=LOCAL_STATE_DIM):
        self.device = resolve_device(device)
        self.hidden = int(hidden)
        self.input_dim = int(input_dim)
        self.learning_rate = float(learning_rate)
        self.updates = 0
        self._rebuild()

    def _rebuild(self):
        """按当前 hidden / input_dim 重建网络与优化器（供 load 兼容旧宽度）。"""
        self.model = self.network_class(
            input_dim=self.input_dim, hidden=self.hidden).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=self.learning_rate)

    # [26-12-11; 15:43] 通用条件接口：PPO-Base 默认无 context，PPO-OM 覆盖。
    def context_for(self, observation, opponent_observation):
        """返回本步策略条件；默认 None（普通 PPO 不使用对手信息）。"""
        return None

    def act_with_context(self, observation, context=None,
                         deterministic=False):
        """按 context 选动作；默认忽略 context，等价于 act。"""
        return self.act(observation, deterministic)

    def _load_model_state(self, state):
        """加载模型权重；条件变体可覆盖以处理新增的子模块。"""
        self.model.load_state_dict(state)

    def act(self, observation, deterministic=False):
        self.model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32),
                device=self.device).unsqueeze(0)
            logits, value = self.model(tensor)
            dist = Categorical(logits=logits)
            action = (logits.argmax(dim=1) if deterministic
                      else dist.sample())
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(value.item())

    def value(self, observation) -> float:
        self.model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32),
                device=self.device).unsqueeze(0)
            _, value = self.model(tensor)
        return float(value.item())

    def actions_for_env(self, env: DuelEnv):
        observations = env.observations()
        return [self.act(observations[i], deterministic=True)[0]
                for i in (0, 1)]

    def _payload(self, config=None):
        # [26-12-10; 18:15] 顶层键与旧 ppo_base.pt 逐项一致。
        return {
            "kind": self.KIND,
            # [26-12-10; 18:19] 记录实例 input_dim；默认 45，与旧 checkpoint 一致。
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "action_dim": ACTION_COUNT,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "config": config or {},
        }

    def save(self, path, config=None):
        atomic_torch_save(self._payload(config), path)

    def load(self, path):
        checkpoint = load_torch(path, map_location=self.device)
        hidden = int(checkpoint.get("hidden", self.hidden))
        input_dim = int(checkpoint.get("input_dim", self.input_dim))
        if hidden != self.hidden or input_dim != self.input_dim:
            self.hidden = hidden
            self.input_dim = input_dim
            self._rebuild()
        # [26-12-11; 15:43] 走可覆盖的加载钩子，PPO-OM 可容忍旧 checkpoint 缺少 cond_weight。
        self._load_model_state(checkpoint["model"])
        self.updates = int(checkpoint.get("updates", 0))
        return checkpoint
#%% --- 功能：PPO 智能体（结束）---


#%% --- 功能：rollout 与 PPO 更新适配 --- [26-12-10; 18:15]
def ppo_update(agent: PPOAgent, batch, args):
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
    advantages = (advantages - advantages.mean()) / (
        advantages.std() + 1e-8)

    count = len(observations)
    indices = np.arange(count)
    losses = []
    for _ in range(int(args.epochs)):
        np.random.shuffle(indices)
        for start in range(0, count, int(args.minibatch)):
            index = indices[start:start + int(args.minibatch)]
            obs = observations[index]
            act = actions[index]
            old = old_logp[index]
            adv = advantages[index]
            ret = returns[index]

            logits, value = agent.model(obs)
            dist = Categorical(logits=logits)
            logp = dist.log_prob(act)
            ratio = (logp - old).exp()
            policy_loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv,
            ).mean()
            value_loss = nn.functional.mse_loss(value, ret)
            entropy = dist.entropy().mean()
            loss = (policy_loss
                    + float(args.value_coef) * value_loss
                    - float(args.entropy_coef) * entropy)
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
            agent.optimizer.step()
            losses.append(float(loss.item()))
    agent.updates += 1
    return float(np.mean(losses)) if losses else float("nan")


def collect_rollout(agent: PPOAgent, env: DuelEnv,
                    rollout_steps, reward_scale=1.0):
    buffers = {
        "obs": [[], []], "actions": [[], []], "logp": [[], []],
        "values": [[], []], "rewards": [[], []],
        "next_values": [[], []], "dones": [[], []],
        # [26-12-11; 15:43] 条件变体保存采样时的 context，更新时不能重新预测。
        "contexts": [[], []],
    }
    episode_rows = []
    observations = env.reset()
    steps_done = 0
    episodes_done = 0
    while steps_done < int(rollout_steps):
        actions = []
        logps = []
        values = []
        contexts = []
        for index in (0, 1):
            context = agent.context_for(
                observations[index], observations[1 - index])
            action, logp, value = agent.act_with_context(
                observations[index], context)
            actions.append(action)
            logps.append(logp)
            values.append(value)
            contexts.append(context)

        result = env.step(actions)
        next_observations = result.observations
        for index in (0, 1):
            buffers["obs"][index].append(
                np.asarray(observations[index], dtype=np.float32))
            buffers["actions"][index].append(actions[index])
            buffers["logp"][index].append(logps[index])
            buffers["values"][index].append(values[index])
            buffers["contexts"][index].append(contexts[index])
            buffers["rewards"][index].append(
                float(result.rewards[index]) * float(reward_scale))
            buffers["dones"][index].append(float(result.done))
            if result.done:
                buffers["next_values"][index].append(0.0)
            else:
                buffers["next_values"][index].append(
                    agent.value(next_observations[index]))
        steps_done += 1

        if result.done:
            agents = result.info["agents"]
            episode_rows.append({
                "score_A": int(agents[0]["score"]),
                "score_B": int(agents[1]["score"]),
                "winner": winner_of(
                    agents[0]["score"], agents[1]["score"],
                    agents[0]["alive"], agents[1]["alive"]),
                "steps": int(result.info["steps"]),
                "body_hit": int(
                    result.info["death_causes"].get("body_hit", 0)),
                "head_on": int(
                    result.info["death_causes"].get("head_on", 0)),
            })
            episodes_done += 1
            observations = env.reset()
        else:
            observations = next_observations
    return buffers, episode_rows, steps_done, episodes_done
#%% --- 功能：rollout 与 PPO 更新适配（结束）---


#%% --- 功能：评估 --- [26-12-10; 18:15]
def evaluate_agent(agent: PPOAgent, args, episodes=20,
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
            # [26-12-11; 15:43] 条件策略评估：A 用预测的 p_B，B 用预测的 p_A。
            context_a = agent.context_for(observations[0], observations[1])
            action_a = agent.act_with_context(
                observations[0], context_a, deterministic=True)[0]
            if opponent == "heuristic":
                action_b = env.heuristic_action(1)
            else:
                context_b = agent.context_for(
                    observations[1], observations[0])
                action_b = agent.act_with_context(
                    observations[1], context_b, deterministic=True)[0]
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
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    print_start("PPO-Base", args, device, results_dir)

    env = make_env(args)
    agent = PPOAgent(hidden=args.hidden, learning_rate=args.lr,
                     device=device)
    print(f"parameters: {count_parameters(agent.model):,}")

    log_path = results_dir / "ppo_base_log.csv"
    eval_path = results_dir / "ppo_base_eval.csv"
    model_path = results_dir / "ppo_base.pt"
    latest_path = results_dir / "ppo_base_latest.pt"
    best_path = results_dir / "ppo_base_best.pt"
    logger = CSVLogger(log_path, [
        "update", "episodes", "steps", "score_A", "score_B", "winner",
        "mean_total", "body_hit", "head_on", "mean_return_A",
        "mean_return_B", "loss", "episodes_per_second", "elapsed_seconds",
    ])
    eval_logger = CSVLogger(eval_path, [
        "update", "opponent", "win_A", "win_B", "draw",
        "mean_score_A", "mean_score_B", "mean_total", "mean_steps",
        "body_hit", "head_on",
    ])
    config = {
        "algorithm": "ppo_base",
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
        "seed": args.seed,
        "updates": args.updates,
        "alpha": args.alpha,
        "beta": args.beta,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(results_dir / "ppo_base_meta.json", config)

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
                "returns": [],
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

            loss = ppo_update(agent, batch, args)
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
                "mean_return_A": float(np.mean(buffers["rewards"][0]))
                if buffers["rewards"][0] else 0.0,
                "mean_return_B": float(np.mean(buffers["rewards"][1]))
                if buffers["rewards"][1] else 0.0,
                "loss": loss,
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
                    f"winA={summary.get('win_A', 0):.1%} "
                    f"loss={loss:.4f} ({row['episodes_per_second']:.2f} ep/s)",
                    flush=True)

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
    write_json(results_dir / "ppo_base_meta.json", config)
    print(f"完成：{model_path} | {format_duration(config['seconds'])}")
    return model_path
#%% --- 功能：训练入口（结束）---


#%% --- 功能：命令行 --- [26-12-10; 18:15]
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PPO-Base 训练")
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

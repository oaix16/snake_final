# [26-12-10; 18:16] 新建：snake_final 双蛇 Tk 图形观战界面（迁移自 multi-agent/play.py）。
"""双蛇算法的图形观战界面。

支持：
    python snake_final/dual_snakes/gui.py --algo dqn_base
    python snake_final/dual_snakes/gui.py --algo dqn_om --model results/dqn_om.pt
    python snake_final/dual_snakes/gui.py --algo ppo_base
    python snake_final/dual_snakes/gui.py --algo ppo_om --opponent heuristic
    python snake_final/dual_snakes/gui.py --algo human
    python snake_final/dual_snakes/gui.py --algo-a dqn_base --algo-b ppo_om

默认从 ``dual_snakes/results/<algo>.pt`` 加载 checkpoint；如果不存在，
会尝试 ``<algo>_latest.pt`` / ``<algo>_best.pt``。人控模式用方向键/WASD
控制 A，B 用启发式。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

#%% --- 功能：导入与常量 --- [26-12-10; 18:16]
# [26-12-10; 18:16] 同时加入 snake_final/ 与 dual_snakes/，保证脚本运行与
# `from gui import MultiAgentApp` 两种方式都能找到 common/env/四个算法模块。
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

# [26-12-10; 18:19] 精简：删除旧文件未使用的 numpy 导入。
from common import ACTION_COUNT, resolve_device  # noqa: E402
from env import DuelEnv, DuelRewardConfig  # noqa: E402
from dqn_base import JOINT_ACTION_COUNT, JointDQNAgent  # noqa: E402
from dqn_om import OMDQNAgent  # noqa: E402
from ppo_base import PPOAgent  # noqa: E402
from ppo_om import PPOOMAgent  # noqa: E402

try:
    import tkinter as tk
except Exception as exc:  # pragma: no cover - 无显示环境下只影响 GUI
    tk = None
    _TK_ERROR = exc
else:
    _TK_ERROR = None

RESULTS_DIR = _PACKAGE_DIR / "results"
COLORS = {
    "bg": "#0b1220",
    "panel": "#111c2e",
    "grid": "#1e293b",
    "wall": "#475569",
    "A": "#22c55e",
    "A_head": "#86efac",
    "B": "#38bdf8",
    "B_head": "#bae6fd",
    "red": "#ef4444",
    "pink": "#ec4899",
    "big_red": "#f59e0b",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}
#%% --- 功能：导入与常量（结束）---


#%% --- 功能：策略封装 --- [26-12-10; 18:16]
class BasePolicy:
    def actions(self, env: DuelEnv):
        raise NotImplementedError


class HeuristicPolicy(BasePolicy):
    def actions(self, env):
        return env.heuristic_action(0), env.heuristic_action(1)


class HumanPolicy(BasePolicy):
    def __init__(self):
        self.action_a = 0

    def set_direction(self, env, direction):
        self.action_a = env.action_for_absolute_direction(0, direction)

    def actions(self, env):
        return self.action_a, env.heuristic_action(1)


class DQNPolicy(BasePolicy):
    def __init__(self, algo, model_path, device, opponent="self"):
        self.algo = algo
        self.opponent = opponent
        if algo == "dqn_base":
            self.agent = JointDQNAgent(hidden=192, device=device)
        elif algo == "dqn_om":
            self.agent = OMDQNAgent(hidden=192, device=device)
        else:
            raise ValueError(algo)
        self.agent.load(model_path)

    def act_agent(self, env, agent_index):
        """只取某一个座位的动作，供 DQN-Base / DQN-OM 混合对战使用。"""
        q = self.agent.q_values(env.joint_state())
        q_a = q[:JOINT_ACTION_COUNT].reshape(ACTION_COUNT, ACTION_COUNT)
        q_b = q[JOINT_ACTION_COUNT:].reshape(ACTION_COUNT, ACTION_COUNT)
        if self.algo == "dqn_base":
            if int(agent_index) == 0:
                return int(q_a.min(axis=1).argmax())
            return int(q_b.min(axis=0).argmax())
        observations = env.observations()
        p_b, p_a = self.agent.predict_opponents(observations)
        if int(agent_index) == 0:
            return int((q_a @ p_b).argmax())
        return int((p_a @ q_b).argmax())

    def actions(self, env):
        if self.algo == "dqn_base":
            if self.opponent == "heuristic":
                q = self.agent.q_values(env.joint_state())
                q_a = q[:JOINT_ACTION_COUNT].reshape(
                    ACTION_COUNT, ACTION_COUNT)
                action_a = int(q_a.min(axis=1).argmax())
                return action_a, env.heuristic_action(1)
            return self.agent.actions_for_env(env)
        if self.opponent == "heuristic":
            observations = env.observations()
            q = self.agent.q_values(env.joint_state())
            q_a = q[:JOINT_ACTION_COUNT].reshape(
                ACTION_COUNT, ACTION_COUNT)
            p_b = self.agent.opponents[0].predict(observations[1])
            action_a = int((q_a @ p_b).argmax())
            return action_a, env.heuristic_action(1)
        return self.agent.actions_for_env(env)


class PPOPolicy(BasePolicy):
    def __init__(self, algo, model_path, device, opponent="self"):
        self.opponent = opponent
        if algo == "ppo_base":
            self.agent = PPOAgent(hidden=128, device=device)
        elif algo == "ppo_om":
            self.agent = PPOOMAgent(hidden=128, device=device)
        else:
            raise ValueError(algo)
        self.agent.load(model_path)

    def act_agent(self, env, agent_index):
        observations = env.observations()
        index = int(agent_index)
        # [26-12-11; 15:43] PPO-OM 需要对方观测算 p_opp；PPO-Base 默认返回 None。
        context = self.agent.context_for(
            observations[index], observations[1 - index])
        return self.agent.act_with_context(
            observations[index], context, deterministic=True)[0]

    def actions(self, env):
        action_a = self.act_agent(env, 0)
        action_b = (env.heuristic_action(1) if self.opponent == "heuristic"
                    else self.act_agent(env, 1))
        return action_a, action_b


class MixedPolicy(BasePolicy):
    """A 用一个模型，B 用另一个模型；支持 DQN-Base/OM 与 PPO-Base/OM。"""

    def __init__(self, policy_a, policy_b):
        self.policy_a = policy_a
        self.policy_b = policy_b

    def actions(self, env):
        return (self.policy_a.act_agent(env, 0),
                self.policy_b.act_agent(env, 1))


def make_single_policy(algo, model_path, device):
    if algo in ("dqn_base", "dqn_om"):
        return DQNPolicy(algo, model_path, device)
    if algo in ("ppo_base", "ppo_om"):
        return PPOPolicy(algo, model_path, device)
    raise ValueError(f"不支持混合对战：{algo}")


def make_policy(args):
    if args.algo in ("heuristic", "human"):
        return HeuristicPolicy() if args.algo == "heuristic" else HumanPolicy()
    if args.algo in ("dqn_base", "dqn_om"):
        return DQNPolicy(args.algo, args.model_path, args.device,
                         opponent=args.opponent)
    return PPOPolicy(args.algo, args.model_path, args.device,
                     opponent=args.opponent)
#%% --- 功能：策略封装（结束）---


#%% --- 功能：图形界面 --- [26-12-10; 18:16]
class MultiAgentApp:
    def __init__(self, root, args, env, policy):
        self.root = root
        self.args = args
        self.env = env
        self.policy = policy
        self.cell = max(8, int(640 / env.grid_size))
        self.board_px = self.cell * env.grid_size
        self.side_px = 230
        self.width = self.board_px + self.side_px
        self.height = max(self.board_px, 520)
        self.canvas = tk.Canvas(
            root, width=self.width, height=self.height,
            bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.round = 0
        self.wins = {"A": 0, "B": 0, "draw": 0}
        self.done = False
        self.auto_reset_job = None
        self.paused = False
        self.last_event = ""

        root.title("Snake Duel | dual_snakes")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda event: self.close())
        root.bind("<space>", lambda event: self.toggle_pause())
        root.bind("<r>", lambda event: self.reset())
        root.bind("<l>", lambda event: self.reload())
        if isinstance(policy, HumanPolicy):
            for key, direction in (
                ("<Up>", 0), ("<w>", 0), ("<W>", 0),
                ("<Right>", 1), ("<d>", 1), ("<D>", 1),
                ("<Down>", 2), ("<s>", 2), ("<S>", 2),
                ("<Left>", 3), ("<a>", 3), ("<A>", 3),
            ):
                root.bind(key, lambda event, d=direction: self.human_input(d))

        self.reset()
        self.tick()

    def human_input(self, direction):
        if isinstance(self.policy, HumanPolicy):
            self.policy.set_direction(self.env, direction)

    def toggle_pause(self):
        self.paused = not self.paused

    def reset(self):
        if self.auto_reset_job is not None:
            self.root.after_cancel(self.auto_reset_job)
            self.auto_reset_job = None
        self.env.reset(seed=self.args.seed + self.round * 31)
        self.round += 1
        self.done = False
        self.last_event = "reset"
        self.draw()

    def reload(self):
        try:
            model_path = Path(self.args.model_path)
            self.policy = make_policy(self.args)
            print(f"reloaded {model_path}")
        except Exception as exc:
            print(f"reload failed: {exc}")

    def tick(self):
        if not self.paused and not self.done:
            try:
                actions = self.policy.actions(self.env)
                result = self.env.step(actions)
                self.last_event = result.info.get("event", "")
                if result.done:
                    self.done = True
                    self.record_result(result.info)
            except Exception as exc:
                print(f"step failed: {exc}")
                self.done = True
        self.draw()
        if self.done and self.auto_reset_job is None:
            self.auto_reset_job = self.root.after(
                max(600, self.args.delay_ms * 12), self.reset)
        self.root.after(max(10, self.args.delay_ms), self.tick)

    def record_result(self, info):
        agents = info["agents"]
        score_a, score_b = agents[0]["score"], agents[1]["score"]
        if score_a > score_b:
            self.wins["A"] += 1
        elif score_b > score_a:
            self.wins["B"] += 1
        else:
            self.wins["draw"] += 1
        self.last_event = f"{info.get('event')}  A {score_a}:{score_b} B"

    def draw(self):
        self.canvas.delete("all")
        env = self.env
        cell = self.cell
        self.canvas.create_rectangle(
            0, 0, self.board_px, self.board_px, fill=COLORS["bg"], outline="")
        for row in range(env.grid_size + 1):
            y = row * cell
            self.canvas.create_line(
                0, y, self.board_px, y, fill=COLORS["grid"])
        for col in range(env.grid_size + 1):
            x = col * cell
            self.canvas.create_line(
                x, 0, x, self.board_px, fill=COLORS["grid"])

        for row, col in env.obstacles:
            self.rect(row, col, COLORS["wall"])
        if env.target is not None:
            row, col = env.target
            self.rect(row, col, COLORS.get(env.target_type, COLORS["red"]),
                      inset=3)
        for index, snake in enumerate(env.snakes):
            if not snake.alive:
                continue
            label = "A" if index == 0 else "B"
            for position, (row, col) in enumerate(snake.body):
                color = (COLORS[f"{label}_head"] if position == 0
                         else COLORS[label])
                self.rect(row, col, color, inset=2 if position else 1)
        self.draw_panel()

    def rect(self, row, col, color, inset=0):
        x0 = col * self.cell + inset
        y0 = row * self.cell + inset
        x1 = (col + 1) * self.cell - inset
        y1 = (row + 1) * self.cell - inset
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="")

    def draw_panel(self):
        env = self.env
        x = self.board_px + 18
        y = 22
        self.canvas.create_text(
            x, y, anchor="nw", fill=COLORS["text"],
            font=("TkDefaultFont", 15, "bold"),
            text=f"Snake Duel · {getattr(self.args, 'display_name', self.args.algo)}")
        y += 32

        info = env.info()
        agents = info["agents"]
        rows = [
            ("A score", str(agents[0]["score"])),
            ("B score", str(agents[1]["score"])),
            ("A length", str(agents[0]["length"])),
            ("B length", str(agents[1]["length"])),
            ("Steps", f"{info['steps']}/{env.max_steps}"),
            ("Round", str(self.round)),
            ("A wins", str(self.wins["A"])),
            ("B wins", str(self.wins["B"])),
            ("Draws", str(self.wins["draw"])),
        ]
        for label, value in rows:
            self.canvas.create_text(
                x, y, anchor="nw", fill=COLORS["muted"],
                font=("TkDefaultFont", 10), text=label)
            self.canvas.create_text(
                x + 140, y, anchor="ne", fill=COLORS["text"],
                font=("TkDefaultFont", 11, "bold"), text=value)
            y += 25

        y += 8
        status = ("Finished" if self.done
                  else "Paused" if self.paused else "Running")
        self.canvas.create_text(
            x, y, anchor="nw", fill=COLORS["text"],
            font=("TkDefaultFont", 11, "bold"), text=f"Status: {status}")
        y += 24
        self.canvas.create_text(
            x, y, anchor="nw", fill=COLORS["muted"],
            font=("TkDefaultFont", 9), width=self.side_px - 28,
            text=f"Event: {self.last_event}\n"
                 f"Heart: {info.get('target_type')}  "
                 f"Remaining: {info.get('target_remaining')}\n"
                 f"alpha={env.reward_config.alpha}  "
                 f"beta={env.reward_config.beta}\n"
                 f"Model: {getattr(self.args, 'model_label', Path(self.args.model_path).name)}")

        y = self.height - 52
        self.canvas.create_text(
            x, y, anchor="nw", fill=COLORS["muted"],
            font=("TkDefaultFont", 9), width=self.side_px - 28,
            text="Space pause · R reset · L reload · Esc quit\n"
                 "Human: arrows/WASD control A")
        if self.done:
            self.canvas.create_text(
                self.board_px / 2, self.board_px / 2,
                fill=COLORS["text"], font=("TkDefaultFont", 24, "bold"),
                text="Round over")

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass
#%% --- 功能：图形界面（结束）---


#%% --- 功能：命令行入口 --- [26-12-10; 18:16]
def default_model_path(algo):
    default_name = f"{algo}.pt"
    candidates = [
        RESULTS_DIR / default_name,
        RESULTS_DIR / default_name.replace(".pt", "_latest.pt"),
        RESULTS_DIR / default_name.replace(".pt", "_best.pt"),
    ]
    existing = [path for path in candidates if path.is_file()]
    if existing:
        return max(existing, key=lambda path: path.stat().st_mtime)
    return candidates[0]


def build_parser():
    parser = argparse.ArgumentParser(description="双蛇图形观战")
    parser.add_argument(
        "--algo",
        choices=["dqn_base", "dqn_om", "ppo_base", "ppo_om",
                 "heuristic", "human"],
        default="dqn_base")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--algo-a",
        choices=["dqn_base", "dqn_om", "ppo_base", "ppo_om"],
        default=None,
        help="A 蛇算法；与 --algo-b 一起使用混合对战")
    parser.add_argument(
        "--algo-b",
        choices=["dqn_base", "dqn_om", "ppo_base", "ppo_om"],
        default=None,
        help="B 蛇算法；与 --algo-a 一起使用混合对战")
    parser.add_argument("--model-a", default=None)
    parser.add_argument("--model-b", default=None)
    parser.add_argument("--opponent", choices=["self", "heuristic"],
                        default="self")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--delay-ms", type=int, default=70)
    # [26-12-12; 19:52] 停用 GUI 冒烟入口。
    # parser.add_argument("--smoke-steps", type=int, default=0,
    #                     help=">0 时只跑指定步数并退出，用于无头验证")
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--obstacles", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--head-on-loss", type=float, default=0.5)
    parser.add_argument("--wall-loss", type=float, default=0.5)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if tk is None:
        print(f"tkinter 不可用：{_TK_ERROR}")
        return 2

    device = resolve_device(args.device)
    args.device = device
    mixed = args.algo_a is not None or args.algo_b is not None

    if mixed:
        if not args.algo_a or not args.algo_b:
            print("混合对战需要同时指定 --algo-a 和 --algo-b。")
            return 2
        path_a = (Path(args.model_a) if args.model_a
                  else default_model_path(args.algo_a))
        path_b = (Path(args.model_b) if args.model_b
                  else default_model_path(args.algo_b))
        missing = [path for path in (path_a, path_b) if not path.is_file()]
        if missing:
            for path in missing:
                print(f"找不到模型：{path}")
            print("先训练，或用 --model-a/--model-b 指定 checkpoint。")
            return 2
        try:
            policy = MixedPolicy(
                make_single_policy(args.algo_a, path_a, device),
                make_single_policy(args.algo_b, path_b, device),
            )
        except Exception as exc:
            print(f"加载策略失败：{exc}")
            return 2
        args.model_path = path_a
        args.model_label = f"A={path_a.name} | B={path_b.name}"
        args.display_name = f"{args.algo_a} vs {args.algo_b}"
    else:
        if args.model:
            args.model_path = Path(args.model)
        elif args.algo in ("dqn_base", "dqn_om", "ppo_base", "ppo_om"):
            args.model_path = default_model_path(args.algo)
        else:
            args.model_path = RESULTS_DIR / "none.pt"

        if args.algo in ("dqn_base", "dqn_om", "ppo_base", "ppo_om"):
            if not args.model_path.is_file():
                print(f"找不到模型：{args.model_path}")
                print("先训练，或用 --model 指定 checkpoint。")
                return 2

        try:
            policy = make_policy(args)
        except Exception as exc:
            print(f"加载策略失败：{exc}")
            return 2
        args.model_label = Path(args.model_path).name
        args.display_name = args.algo

    reward_config = DuelRewardConfig(
        alpha=args.alpha, beta=args.beta,
        head_on_loss=args.head_on_loss, wall_loss=args.wall_loss,
    )
    env = DuelEnv(
        grid_size=args.grid_size, obstacle_count=args.obstacles,
        max_steps=args.max_steps, seed=args.seed,
        reward_config=reward_config, single_death_ends_round=True,
    )

    root = tk.Tk()
    app = MultiAgentApp(root, args, env, policy)
    # [26-12-12; 19:52] 停用 GUI 冒烟入口。
    # if args.smoke_steps > 0:
    #     for _ in range(int(args.smoke_steps)):
    #         if app.done:
    #             app.reset()
    #         try:
    #             actions = policy.actions(env)
    #             result = env.step(actions)
    #             app.last_event = result.info.get("event", "")
    #             if result.done:
    #                 app.done = True
    #                 app.record_result(result.info)
    #         except Exception as exc:
    #             print(f"smoke step failed: {exc}")
    #             break
    #         app.draw()
    #         root.update_idletasks()
    #         root.update()
    #     root.destroy()
    #     print("GUI smoke OK")
    #     return 0
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行入口（结束）---

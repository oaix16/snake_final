# [26-12-10; 18:06] 新建：snake_final 单蛇 GUI（human / random / dqn / ppo 观战）。
"""贪吃蛇图形界面：手动玩、随机策略，或观战 DQN / PPO。

从 ``single_snake/snake_gui.py`` 迁移，交互、命令行参数与深色方块风格保持不变：
环境统一由 ``env.make_env()`` 构造，界面看到的动态截止、回访惩罚与训练一致。
本文件不再搬运旧 GUI 里已停用的浅色配色 / 圆形蛇身等注释代码，
历史改动见原文件；这里只保留最终生效的实现。

用法（模型默认从脚本同目录的 results/ 读取，和 CWD 无关）：
  python snake_final/single_snake/gui.py --mode human
  python snake_final/single_snake/gui.py --mode dqn
  python snake_final/single_snake/gui.py --mode ppo
  python snake_final/single_snake/gui.py --mode ppo --model snake_final/single_snake/results/ppo_latest.pt --delay-ms 80
  python snake_final/single_snake/gui.py --mode ppo --policy sample

按键：
  方向键 / WASD   手动转向（仅 human 模式）
  R              重开一局
  L              重新加载模型（训练中途也能看最新 checkpoint）
  空格            暂停 / 继续
  N              暂停时单步前进
  + / -          加快 / 减慢
  Esc            退出
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# [26-12-10; 18:06] snake_final/ 提供 common.py，本目录提供 env / dqn / ppo；
# 两种路径都加入 sys.path，脚本直接运行或被 import 都能找到依赖。
_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent
for _path in (str(_PROJECT_ROOT), str(_PACKAGE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import tkinter as tk
from tkinter import font as tkfont

from common import set_seed
from env import ENV_CONFIG, STATE_DIM, make_env

# [26-12-10; 18:06] 心形配置从 env 取；若该版本 env 未转出，则回退到 common
#（两份内容相同，都来自 snake_env.HEART_TYPES）。
try:
    from env import HEART_TYPES
except ImportError:
    from common import HEART_TYPES

# [26-12-10; 18:06] 默认模型目录随脚本定位，checkpoint 文件名与旧 GUI 完全一致。
RESULTS_DIR = _PACKAGE_DIR / "results"
DEFAULT_MODELS = {
    "dqn": (str(RESULTS_DIR / "dqn_latest.pt"),
            str(RESULTS_DIR / "dqn_snake.pt")),
    "ppo": (str(RESULTS_DIR / "ppo_latest.pt"),
            str(RESULTS_DIR / "ppo_snake.pt")),
}
HEART_LABELS = {
    "red": "Red heart",
    "pink": "Pink heart",
    "big_red": "Timed big heart",
}


#%% --- 功能：选择可用的界面字体 --- [26-12-10; 18:06]
def pick_ui_font(root):
    """优先中文字体，找不到就退回 DejaVu / 系统默认，避免出现方块字。"""
    try:
        families = set(tkfont.families(root))
    except tk.TclError:
        return "TkDefaultFont"
    for name in (
        "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "WenQuanYi Micro Hei", "DejaVu Sans", "Segoe UI",
    ):
        if name in families:
            return name
    return "TkDefaultFont"
#%% --- 功能：选择可用的界面字体（结束）---


#%% --- 功能：选择观战用的模型文件 --- [26-12-10; 18:06]
def resolve_model_path(mode, model_path):
    """优先用已存在的 checkpoint，方便训练途中直接观战。"""
    if model_path:
        return Path(model_path)
    for candidate in DEFAULT_MODELS.get(mode, ()):
        if Path(candidate).exists():
            return Path(candidate)
    return Path(DEFAULT_MODELS[mode][-1])
#%% --- 功能：选择观战用的模型文件（结束）---


#%% --- 功能：图形界面主类 --- [26-12-10; 18:06]
class SnakeGUI:
    GRID_SIZE = ENV_CONFIG["grid_size"]
    # 深色调色板：棋盘在左，右侧竖排数据面板（沿用旧 GUI 最终版）。
    BACKGROUND = "#0b1220"
    GRID = "#1e293b"
    BOARD = "#0b1220"
    SNAKE_HEAD = "#86efac"
    SNAKE_BODY = "#22c55e"
    OBSTACLE = "#475569"
    PANEL_TEXT = "#e2e8f0"
    PANEL_MUTED = "#94a3b8"
    TARGET_COLORS = {
        "red": "#ef4444",
        "pink": "#ec4899",
        "big_red": "#f59e0b",
    }

    def __init__(
        self,
        root,
        mode="human",
        model_path=None,
        seed=2026,
        delay_ms=180,
        cell_size=None,
        policy="greedy",
    ):
        self.root = root
        self.mode = mode
        self.policy = policy
        self.ui_font = pick_ui_font(root)
        self.BOARD_LEFT = 0
        self.BOARD_TOP = 0
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        available_width = max(460, screen_width - 390)
        available_height = max(460, screen_height - 210)
        auto_tile = min(
            24,
            available_width // self.GRID_SIZE,
            available_height // self.GRID_SIZE,
        )
        self.TILE = max(12, int(cell_size or auto_tile))
        self.BOARD_SIZE = self.GRID_SIZE * self.TILE
        self.PANEL_WIDTH = 240
        self.WIDTH = self.BOARD_SIZE + self.PANEL_WIDTH
        self.HEIGHT = max(self.BOARD_SIZE, 640)

        # 同一个 make_env：与 DQN / PPO 训练时逐项相同的环境参数。
        self.env = make_env(seed=seed)
        self.base_delay_ms = max(20, int(delay_ms))
        self.delay_ms = self.base_delay_ms
        self.paused = False
        self.random_rng = random.Random(seed)
        self.agent = None
        self.model_path = None
        self.requested_direction = None
        self.game_over_ticks = 0
        self.last_reward = 0.0
        self.last_event = "reset"
        self.episodes = 0
        self.last_info = self.env.info()

        if mode in ("dqn", "ppo"):
            self._load_agent()

        self.root.title("Snake - DQN / PPO viewer")
        self.root.resizable(False, False)
        self.root.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.canvas = tk.Canvas(
            root,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg=self.BACKGROUND,
            highlightthickness=0,
        )
        self.canvas.pack()

        self.root.bind("<Up>", lambda _event: self.set_direction(0))
        self.root.bind("<Right>", lambda _event: self.set_direction(1))
        self.root.bind("<Down>", lambda _event: self.set_direction(2))
        self.root.bind("<Left>", lambda _event: self.set_direction(3))
        self.root.bind("w", lambda _event: self.set_direction(0))
        self.root.bind("d", lambda _event: self.set_direction(1))
        self.root.bind("s", lambda _event: self.set_direction(2))
        self.root.bind("a", lambda _event: self.set_direction(3))
        self.root.bind("<Key-r>", self.restart)
        self.root.bind("<Key-l>", self.reload_model)
        self.root.bind("<space>", self.toggle_pause)
        self.root.bind("<Key-n>", self.step_once)
        self.root.bind("<Key-plus>", lambda _event: self.change_speed(1.25))
        self.root.bind("<Key-equal>", lambda _event: self.change_speed(1.25))
        self.root.bind("<Key-minus>", lambda _event: self.change_speed(0.8))
        self.root.bind("<Escape>", lambda _event: self.root.destroy())

        self.reset_game()
        self.root.after(250, self.tick)

    #%% --- 功能：加载 / 重载模型 --- [26-12-10; 18:06]
    def _load_agent(self):
        # [26-12-10; 18:06] 延迟导入智能体：human / random 模式不需要装 torch 也能开界面。
        from dqn import DQNAgent
        from ppo import PPOAgent

        self.model_path = resolve_model_path(self.mode, self.model_path)
        agent = DQNAgent() if self.mode == "dqn" else PPOAgent()
        try:
            agent.load(self.model_path)
        except FileNotFoundError:
            raise SystemExit(
                f"Model not found: {self.model_path}\n"
                "Train one first, for example:\n"
                "  python snake_final/single_snake/ppo.py --updates 200\n"
                "  python snake_final/single_snake/dqn.py --episodes 1500 "
                "--episodes 1500"
            )
        self.agent = agent

    def reload_model(self, _event=None):
        if self.mode not in ("dqn", "ppo"):
            return
        self._load_agent()
        print(f"Reloaded {self.model_path}")
    #%% --- 功能：加载 / 重载模型（结束）---

    #%% --- 功能：对局控制（重开、暂停、变速） --- [26-12-10; 18:06]
    def reset_game(self):
        self.env.reset()
        self.requested_direction = None
        self.game_over_ticks = 0
        self.last_reward = 0.0
        self.last_event = "reset"
        self.last_info = self.env.info()

    def restart(self, _event=None):
        self.episodes += 1
        self.reset_game()

    def set_direction(self, direction):
        self.requested_direction = direction
        if self.game_over_ticks > 0:
            self.reset_game()

    def toggle_pause(self, _event=None):
        self.paused = not self.paused

    def step_once(self, _event=None):
        if self.paused and self.game_over_ticks == 0:
            self.advance()

    def change_speed(self, factor):
        self.delay_ms = int(min(800, max(20, self.delay_ms * factor)))
    #%% --- 功能：对局控制（结束）---

    #%% --- 功能：选择动作 --- [26-12-10; 18:06]
    def choose_action(self):
        state = self.env.state()
        if self.mode == "dqn":
            return self.agent.act(state, 0.0)
        if self.mode == "ppo":
            deterministic = self.policy != "sample"
            return self.agent.act(state, deterministic=deterministic)
        if self.mode == "random":
            return self.random_rng.randrange(3)
        if self.requested_direction is None:
            return 0
        action = self.env.action_for_absolute_direction(
            self.requested_direction)
        self.requested_direction = None
        return 0 if action is None else action
    #%% --- 功能：选择动作（结束）---

    #%% --- 功能：推进一帧 --- [26-12-10; 18:06]
    def advance(self):
        action = self.choose_action()
        result = self.env.step(action)
        self.last_reward = float(result.reward)
        self.last_info = result.info
        self.last_event = str(result.info["event"])
        if result.done:
            self.game_over_ticks = 1

    def tick(self):
        if not self.paused:
            if self.game_over_ticks == 0:
                self.advance()
            else:
                self.game_over_ticks += 1
                if self.game_over_ticks >= 20:
                    self.episodes += 1
                    self.reset_game()
        self.draw()
        self.root.after(self.delay_ms, self.tick)
    #%% --- 功能：推进一帧（结束）---

    #%% --- 功能：绘制棋盘 --- [26-12-10; 18:06]
    def cell_box(self, row, col, inset=2):
        x1 = self.BOARD_LEFT + col * self.TILE + inset
        y1 = self.BOARD_TOP + row * self.TILE + inset
        x2 = self.BOARD_LEFT + (col + 1) * self.TILE - inset
        y2 = self.BOARD_TOP + (row + 1) * self.TILE - inset
        return x1, y1, x2, y2

    def rect(self, row, col, color, inset=0):
        """方块绘制的地基：障碍 / 目标 / 蛇都复用它。"""
        x1, y1, x2, y2 = self.cell_box(row, col, inset)
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

    def draw_board(self):
        left = self.BOARD_LEFT
        top = self.BOARD_TOP
        size = self.BOARD_SIZE
        self.canvas.create_rectangle(
            left, top, left + size, top + size,
            fill=self.BOARD, outline="")
        for index in range(self.GRID_SIZE + 1):
            offset = index * self.TILE
            self.canvas.create_line(
                left + offset, top, left + offset, top + size,
                fill=self.GRID)
            self.canvas.create_line(
                left, top + offset, left + size, top + offset,
                fill=self.GRID)

    def draw_obstacles(self):
        for row, col in self.env.obstacles:
            self.rect(row, col, self.OBSTACLE)
    #%% --- 功能：绘制棋盘（结束）---

    #%% --- 功能：绘制目标与蛇 --- [26-12-10; 18:06]
    def draw_target(self):
        if self.env.target is None:
            return
        row, col = self.env.target
        # 目标按心形类型着色的实心方块（inner inset 3）。
        color = self.TARGET_COLORS.get(
            self.env.target_type, self.TARGET_COLORS["red"])
        self.rect(row, col, color, inset=3)

    def draw_snake(self):
        # 蛇身全部方块；头用浅一号的绿色并放大 1 px，尾巴与身体同色。
        for index in range(len(self.env.snake) - 1, -1, -1):
            row, col = self.env.snake[index]
            is_head = index == 0
            fill = self.SNAKE_HEAD if is_head else self.SNAKE_BODY
            self.rect(row, col, fill, inset=1 if is_head else 2)
    #%% --- 功能：绘制目标与蛇（结束）---

    #%% --- 功能：右侧竖排数据面板 --- [26-12-10; 18:06]
    def draw_panel(self):
        info = self.last_info
        x = self.BOARD_SIZE + 18
        y = 22
        self.canvas.create_text(
            x, y, anchor="nw", text=f"SNAKE · {self.mode}",
            fill=self.PANEL_TEXT, font=(self.ui_font, 15, "bold"))
        y += 26
        self.canvas.create_text(
            x, y, anchor="nw",
            text=(f"{self.delay_ms} ms · {self.GRID_SIZE}×"
                  f"{self.GRID_SIZE} · {STATE_DIM}D · {self.policy}"),
            fill=self.PANEL_MUTED, font=(self.ui_font, 9),
            width=self.PANEL_WIDTH - 28)
        y += 34

        rows = [
            ("Score", f"{info['score']}"),
            ("Length", f"{info['length']}"),
            ("Steps", f"{info['steps']}"),
            ("Last reward", f"{self.last_reward:+.3f}"),
            ("Event", self.last_event),
            ("Deadline", f"{info['elapsed']} / {info['deadline']}"),
            ("Overdue", f"{info['overdue']}"),
            ("Revisits", f"{info['revisits']}"),
            ("Revisit window", f"{info['revisit_window']}"),
        ]
        for label, value in rows:
            self.canvas.create_text(
                x, y, anchor="nw", text=label,
                fill=self.PANEL_MUTED, font=(self.ui_font, 10))
            self.canvas.create_text(
                x + self.PANEL_WIDTH - 36, y, anchor="ne", text=value,
                fill=self.PANEL_TEXT, font=(self.ui_font, 10, "bold"))
            y += 23
        y += 6

        if self.paused:
            status = "Paused"
        elif self.game_over_ticks > 0:
            status = "Game over"
        else:
            status = "Running"
        self.canvas.create_text(
            x, y, anchor="nw", text=f"Status: {status}",
            fill=self.PANEL_TEXT, font=(self.ui_font, 11, "bold"))
        y += 24

        heart = f"Heart: {self.env.target_type or 'none'}"
        if self.env.target_remaining is not None:
            heart += f"    Remaining: {self.env.target_remaining}"
        self.canvas.create_text(
            x, y, anchor="nw", text=f"{heart}\nEvent: {self.last_event}",
            fill=self.PANEL_MUTED, font=(self.ui_font, 9),
            width=self.PANEL_WIDTH - 28)
        y += 34

        self.canvas.create_text(
            x, y, anchor="nw", text="Targets",
            fill=self.PANEL_TEXT, font=(self.ui_font, 11, "bold"))
        y += 22
        for heart_type, config in HEART_TYPES.items():
            color = self.TARGET_COLORS.get(
                heart_type, self.TARGET_COLORS["red"])
            self.canvas.create_rectangle(
                x, y, x + 12, y + 12, fill=color, outline="")
            effect = (
                f"+{config['score']} pts   +{config['reward']:g} reward   "
                f"length +{config['grow']}"
            )
            if config["lifetime"] is not None:
                effect += f"   lifetime {config['lifetime']}"
            self.canvas.create_text(
                x + 20, y - 3, anchor="nw",
                text=f"{HEART_LABELS.get(heart_type, heart_type)}\n{effect}",
                fill=self.PANEL_MUTED, font=(self.ui_font, 8),
                width=self.PANEL_WIDTH - 34)
            y += 48

        y += 2
        self.canvas.create_text(
            x, y, anchor="nw",
            text=("Reward = heart + shaping\n"
                  "- step / collision / revisit\n"
                  "- deadline cutoff (-0.5)"),
            fill=self.PANEL_MUTED, font=(self.ui_font, 8),
            width=self.PANEL_WIDTH - 28)

        # 按键提示拆成 4 行短句，避免最后一行被窗口底边裁掉。
        controls = (
            "Arrows / WASD: move\n"
            "R: restart   L: reload\n"
            "Space: pause   N: step\n"
            "+/-: speed   Esc: quit"
            if self.mode == "human" else
            f"{self.mode} auto-play\n"
            "R: restart   L: reload\n"
            "Space: pause   N: step\n"
            "+/-: speed   Esc: quit"
        )
        self.canvas.create_text(
            x, self.HEIGHT - 78, anchor="nw", text=controls,
            fill=self.PANEL_MUTED, font=(self.ui_font, 9),
            width=self.PANEL_WIDTH - 28)
    #%% --- 功能：右侧竖排数据面板（结束）---

    def draw_game_over(self):
        center_x = self.BOARD_SIZE / 2
        center_y = self.BOARD_SIZE / 2
        self.canvas.create_text(
            center_x, center_y - 12, text="Game over",
            fill=self.PANEL_TEXT, font=(self.ui_font, 26, "bold"))
        self.canvas.create_text(
            center_x, center_y + 26,
            text=f"score {self.last_info['score']}  -  R to restart",
            fill=self.PANEL_MUTED, font=(self.ui_font, 12))

    def draw(self):
        self.canvas.delete("all")
        self.draw_board()
        self.draw_obstacles()
        self.draw_target()
        self.draw_snake()
        self.draw_panel()
        if self.game_over_ticks > 0:
            self.draw_game_over()
#%% --- 功能：图形界面主类（结束）---


#%% --- 功能：命令行入口 --- [26-12-10; 18:06]
def build_parser():
    parser = argparse.ArgumentParser(
        description="Snake GUI: human, random, DQN or PPO spectating")
    parser.add_argument(
        "--mode", choices=["human", "random", "dqn", "ppo"],
        default="human",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--delay-ms", type=int, default=150)
    parser.add_argument(
        "--cell-size", type=int, default=0,
        help="cell size in pixels; 0 picks a size from the screen",
    )
    parser.add_argument(
        "--policy", choices=["greedy", "sample"], default="greedy",
        help="PPO 观战时用确定性动作还是按分布采样",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    root = tk.Tk()
    SnakeGUI(
        root,
        mode=args.mode,
        model_path=args.model,
        seed=args.seed,
        delay_ms=args.delay_ms,
        cell_size=args.cell_size or None,
        policy=args.policy,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行入口（结束）---

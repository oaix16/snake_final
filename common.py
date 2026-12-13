# [26-12-10; 18:00] 新建：snake_final 的共享模块。
"""单蛇 / 双蛇共享的定义与工具。

包含：
- 动作与方向（DIRECTIONS / ACTION_COUNT / ACTION_LABELS）；
- 三类心形目标（HEART_TYPES / HEART_NAMES）；
- 棋盘数值（GRID_SIZE / OBSTACLE_COUNT / MAX_STEPS）与连续墙段生成；
- 网格工具 GridWorld：边界、移动、相对动作、BFS 距离场、射线、墙距；
- 通用训练工具：seed / device / ReplayBuffer / CSVLogger / checkpoint / 汇总。

单蛇与双蛇各自的环境只实现自己的规则（出生、状态、奖励、结算），
公共的网格与动作语义全部从这里取，避免重复实现。
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np

#%% --- 功能：动作与方向 --- [26-12-10; 18:00]
DIRECTIONS = (
    (-1, 0),   # 上
    (0, 1),    # 右
    (1, 0),    # 下
    (0, -1),   # 左
)
ACTION_LABELS = ("forward", "left", "right")
ACTION_COUNT = 3
#%% --- 功能：动作与方向（结束）---


#%% --- 功能：三类心形目标 --- [26-12-10; 18:00]
HEART_TYPES = {
    "red": {
        "name": "普通红心",
        "weight": 0.70,
        "score": 10,
        "reward": 1.0,
        "grow": 1,
        "shrink": 0,
        "lifetime": None,
        "color": "#E84A5F",
        "size": 1.0,
    },
    "pink": {
        "name": "高分红心",
        "weight": 0.24,
        "score": 30,
        "reward": 3.0,
        "grow": 2,
        "shrink": 0,
        "lifetime": None,
        "color": "#FF8FB1",
        "size": 1.0,
    },
    "big_red": {
        "name": "限时大红心",
        "weight": 0.06,
        "score": 60,
        "reward": 6.0,
        "grow": 2,
        "shrink": 0,
        "lifetime": 120,
        "color": "#D7263D",
        "size": 1.35,
    },
}
HEART_NAMES = tuple(HEART_TYPES.keys())
#%% --- 功能：三类心形目标（结束）---


#%% --- 功能：棋盘数值 --- [26-12-10; 18:00]
GRID_SIZE = 32
OBSTACLE_COUNT = 48
MAX_STEPS = 2000
#%% --- 功能：棋盘数值（结束）---


#%% --- 功能：连续墙段生成 --- [26-12-10; 18:00]
def generate_obstacles(grid_size, obstacle_count, rng, forbidden=()):
    """在棋盘内生成连续墙段；不同墙段之间保留一格缓冲。

    forbidden 中的格子（如蛇身、出生区域）不会变成障碍。
    单蛇与双蛇共用这一实现，保证墙体风格一致。
    """
    forbidden = set(forbidden)
    obstacles = set()
    attempts = 0
    max_attempts = 800
    while len(obstacles) < int(obstacle_count) and attempts < max_attempts:
        attempts += 1
        horizontal = bool(rng.integers(0, 2))
        length = int(rng.integers(4, 9))
        margin = 2

        if horizontal:
            row = int(rng.integers(margin, grid_size - margin))
            col = int(rng.integers(
                margin, grid_size - margin - length + 1))
            segment = {(row, col + offset) for offset in range(length)}
        else:
            row = int(rng.integers(
                margin, grid_size - margin - length + 1))
            col = int(rng.integers(margin, grid_size - margin))
            segment = {(row + offset, col) for offset in range(length)}

        if any(cell in forbidden or cell in obstacles for cell in segment):
            continue

        # 与已有墙段保持一格距离，避免形成封闭小区域。
        touching_other_wall = any(
            (row + dr, col + dc) in obstacles - segment
            for row, col in segment
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if dr != 0 or dc != 0
        )
        if touching_other_wall:
            continue
        obstacles.update(segment)
    return obstacles
#%% --- 功能：连续墙段生成（结束）---


#%% --- 功能：共享网格工具 --- [26-12-10; 18:00]
class GridWorld:
    """网格、障碍、方向、BFS 与射线的共用基类。"""

    def __init__(self, grid_size=GRID_SIZE, obstacle_count=OBSTACLE_COUNT,
                 rng=None):
        self.grid_size = int(grid_size)
        self.obstacle_count = int(obstacle_count)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.obstacles: set[tuple[int, int]] = set()
        self._field_cache: dict[tuple[int, int], np.ndarray] = {}

    def _in_bounds(self, position) -> bool:
        row, col = position
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size

    def _next_position(self, position, direction):
        dr, dc = DIRECTIONS[direction]
        return position[0] + dr, position[1] + dc

    @staticmethod
    def _relative_direction(direction, action):
        if action == 0:
            return direction
        if action == 1:
            return (direction - 1) % 4
        if action == 2:
            return (direction + 1) % 4
        raise ValueError("动作只能是 0、1、2")

    @staticmethod
    def _action_for_direction(current_direction, target_direction):
        """把绝对方向转成相对动作；反向输入返回 None。"""
        target_direction = int(target_direction) % 4
        if target_direction == current_direction:
            return 0
        if target_direction == (current_direction - 1) % 4:
            return 1
        if target_direction == (current_direction + 1) % 4:
            return 2
        return None

    def _grid_distance(self, start, goal, blocked) -> int:
        """绕过 blocked 的最短路；终点即使被占也允许作为终点。"""
        far = self.grid_size * self.grid_size
        if goal is None:
            return far
        if start == goal:
            return 0
        blocked = set(blocked)
        blocked.discard(start)
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            (row, col), distance = queue.popleft()
            for dr, dc in DIRECTIONS:
                nxt = (row + dr, col + dc)
                if nxt in visited:
                    continue
                if not self._in_bounds(nxt):
                    continue
                if nxt == goal:
                    return distance + 1
                if nxt in blocked:
                    continue
                visited.add(nxt)
                queue.append((nxt, distance + 1))
        return far

    def _field_from(self, source) -> np.ndarray | None:
        """从 source 出发的 BFS 距离场（只把障碍和边界当墙，忽略蛇身）。"""
        if source is None:
            return None
        cached = self._field_cache.get(source)
        if cached is not None:
            return cached
        grid = self.grid_size
        far = grid * grid
        field = np.full((grid, grid), far, dtype=np.int32)
        field[source] = 0
        queue = deque([source])
        while queue:
            row, col = queue.popleft()
            for dr, dc in DIRECTIONS:
                nxt = (row + dr, col + dc)
                if not self._in_bounds(nxt):
                    continue
                if nxt in self.obstacles:
                    continue
                if field[nxt] != far:
                    continue
                field[nxt] = field[row, col] + 1
                queue.append(nxt)
        self._field_cache[source] = field
        return field

    def _wall_distance(self, start, direction) -> int:
        """沿方向走到出界所需的步数。"""
        dr, dc = DIRECTIONS[direction]
        row, col = start
        steps = 1
        while True:
            row += dr
            col += dc
            if not self._in_bounds((row, col)):
                return steps
            steps += 1

    def _ray_to_set(self, start, direction, targets, blockers):
        """沿方向找 targets 中第一个格子；被 blockers 截断则返回 None。"""
        dr, dc = DIRECTIONS[direction]
        row, col = start
        steps = 1
        while True:
            row += dr
            col += dc
            if not self._in_bounds((row, col)):
                return None
            cell = (row, col)
            if cell in targets:
                return steps
            if cell in blockers:
                return None
            steps += 1
#%% --- 功能：共享网格工具（结束）---


#%% --- 功能：seed / 设备 / 保存 --- [26-12-10; 18:00]
def set_seed(seed) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested=None):
    import torch
    if requested in (None, "", "auto"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(requested))
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[device] 没有可用 CUDA/ROCm，回退 CPU")
        device = torch.device("cpu")
    return device


def atomic_torch_save(payload, path) -> None:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


def load_torch(path, map_location="cpu"):
    import torch
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{path}")
    try:
        return torch.load(path, map_location=map_location,
                          weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n", encoding="utf-8")
    os.replace(temp, path)


def epsilon_at(step, decay_steps, epsilon_end=0.03) -> float:
    if decay_steps <= 0:
        return float(epsilon_end)
    return max(float(epsilon_end),
               1.0 - step / decay_steps * (1.0 - float(epsilon_end)))


def format_duration(seconds) -> str:
    try:
        value = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return "--:--:--"
    hours, rest = divmod(value, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
#%% --- 功能：seed / 设备 / 保存（结束）---


#%% --- 功能：经验回放与日志 --- [26-12-10; 18:00]
class ReplayBuffer:
    """单蛇 DQN 的 (state, action, reward, next_state, done) 回放。"""

    def __init__(self, capacity=100000):
        self.capacity = int(capacity)
        self.data = deque(maxlen=self.capacity)

    def __len__(self):
        return len(self.data)

    def add(self, state, action, reward, next_state, done):
        self.data.append((
            np.asarray(state, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32).copy(),
            float(done),
        ))

    def sample(self, batch_size):
        batch = random.sample(self.data, min(int(batch_size), len(self.data)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return {
            "state": np.asarray(states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.int64),
            "reward": np.asarray(rewards, dtype=np.float32),
            "next_state": np.asarray(next_states, dtype=np.float32),
            "done": np.asarray(dones, dtype=np.float32),
        }


class JointReplayBuffer:
    """双蛇联合动作 DQN 的回放。"""

    def __init__(self, capacity=100000):
        self.capacity = int(capacity)
        self.data = deque(maxlen=self.capacity)

    def __len__(self):
        return len(self.data)

    def add(self, joint, combo, rewards, next_joint, done, obs, next_obs):
        self.data.append((
            np.asarray(joint, dtype=np.float32).copy(),
            int(combo),
            np.asarray(rewards, dtype=np.float32).copy(),
            np.asarray(next_joint, dtype=np.float32).copy(),
            float(done),
            np.asarray(obs, dtype=np.float32).copy(),
            np.asarray(next_obs, dtype=np.float32).copy(),
        ))

    def sample(self, batch_size, device=None):
        import torch
        batch = random.sample(self.data, min(int(batch_size), len(self.data)))
        joints, combos, rewards, next_joints, dones, obs, next_obs = zip(*batch)
        device = device or torch.device("cpu")

        def tensor(array, dtype=torch.float32):
            return torch.as_tensor(np.asarray(array), dtype=dtype,
                                   device=device)

        return {
            "joint": tensor(joints),
            "combo": torch.as_tensor(combos, dtype=torch.int64,
                                     device=device),
            "rewards": tensor(rewards),
            "next_joint": tensor(next_joints),
            "done": tensor(dones),
            "obs": tensor(obs),
            "next_obs": tensor(next_obs),
        }


class CSVLogger:
    def __init__(self, path, fieldnames, resume=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._file = self.path.open(
            "a" if resume else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file, fieldnames=self.fieldnames, extrasaction="ignore")
        if not resume or self.path.stat().st_size == 0:
            self._writer.writeheader()

    def log(self, row):
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._file.flush()

    def close(self):
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass
#%% --- 功能：经验回放与日志（结束）---


#%% --- 功能：显存限制 --- [26-12-12; 13:27]
def limit_gpu_memory(device, gb: float) -> None:
    """把 PyTorch 的显存分配器限制在约 gb GiB；0 表示不限制。"""
    if gb <= 0 or getattr(device, "type", None) != "cuda":
        return
    import torch
    try:
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = min(1.0, float(gb) * 1024 ** 3 / max(1, total))
        index = (device.index if device.index is not None
                 else torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        print(f"[gpu] limit={gb:.1f} GiB total={total / 1024 ** 3:.1f} GiB "
              f"fraction={fraction:.3f}")
    except Exception as exc:
        print(f"[gpu] 显存限制设置失败，继续不限制：{exc}")
#%% --- 功能：显存限制（结束）---


#%% --- 功能：评估汇总与通用 CLI --- [26-12-10; 18:00]
def winner_of(score_a, score_b, alive_a=True, alive_b=True) -> str:
    """先比分数；同分时存活者胜；都死且同分才算平局。"""
    if score_a > score_b:
        return "A"
    if score_b > score_a:
        return "B"
    if alive_a and not alive_b:
        return "A"
    if alive_b and not alive_a:
        return "B"
    return "draw"


def summarize(rows) -> dict:
    rows = list(rows)
    if not rows:
        return {}

    def mean(key):
        values = [float(row.get(key, 0.0)) for row in rows]
        return float(np.mean(values))

    wins = {name: 0 for name in ("A", "B", "draw")}
    for row in rows:
        wins[str(row.get("winner", "draw"))] = (
            wins.get(str(row.get("winner", "draw")), 0) + 1)
    count = max(1, len(rows))
    return {
        "episodes": len(rows),
        "win_A": wins.get("A", 0) / count,
        "win_B": wins.get("B", 0) / count,
        "draw": wins.get("draw", 0) / count,
        "mean_score_A": mean("score_A"),
        "mean_score_B": mean("score_B"),
        "mean_total": mean("score_A") + mean("score_B"),
        "mean_steps": mean("steps"),
        "body_hit": mean("body_hit"),
        "head_on": mean("head_on"),
    }


def summarize_single_rows(rows) -> dict:
    """单蛇评估：按局汇总 score / length / return。"""
    scores = [row["score"] for row in rows]
    lengths = [row["length"] for row in rows]
    returns = [row["return"] for row in rows]
    count = len(rows)
    return {
        "episodes": count,
        "mean_score": float(np.mean(scores)) if count else 0.0,
        "std_score": (float(np.std(scores, ddof=1)) if count > 1 else 0.0),
        "max_score": int(np.max(scores)) if count else 0,
        "min_score": int(np.min(scores)) if count else 0,
        "mean_length": float(np.mean(lengths)) if count else 0.0,
        "mean_return": float(np.mean(returns)) if count else 0.0,
    }


def count_parameters(model) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def print_start(name, args, device, results_dir) -> None:
    print(f"[{name}] device={device} results={results_dir}")
    print(f"[{name}] args={vars(args)}")


def add_common_args(parser, default_results_dir, default_episodes=3000):
    parser.add_argument("--episodes", type=int, default=default_episodes)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results-dir", default=str(default_results_dir))
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE)
    parser.add_argument("--obstacles", type=int, default=OBSTACLE_COUNT)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--torch-threads", type=int, default=0)
#%% --- 功能：评估汇总与通用 CLI（结束）---

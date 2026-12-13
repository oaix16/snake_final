# [26-12-10; 18:05] 新建：snake_final 双蛇环境（与 multi-agent/env_duel.py 行为逐位一致）。
"""双蛇环境：基础环境 + multi-agent 规则层。

文件分两段：
1. 基础双蛇环境 ``MultiSnakeEnv``：出生点、障碍与心形生成、截止、BFS 距离场、
   棋盘工具；
2. 多智能体规则层 ``DuelEnv``：身体碰撞与分数转移、45 / 94 维状态与
   可配奖励（``DuelRewardConfig``）。

与旧 ``multi-agent/env_duel.py`` 的差别只在实现：网格、墙段、移动、方向、
BFS 距离场、射线与墙距全部走 ``snake_final/common.py``；出生、状态编码、
奖励、截止与结算语义保持不变。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

#%% --- 功能：导入共享模块 --- [26-12-10; 18:05]
try:  # 包内导入：snake_final.dual_snakes.env
    from ..common import (
        ACTION_COUNT,
        DIRECTIONS,
        GRID_SIZE,
        HEART_NAMES,
        HEART_TYPES,
        MAX_STEPS,
        OBSTACLE_COUNT,
        GridWorld,
        generate_obstacles,
    )
except ImportError:  # 直接导入：sys.path 指向 snake_final 与 dual_snakes
    _PACKAGE_DIR = Path(__file__).resolve().parent
    _FINAL_DIR = _PACKAGE_DIR.parent
    for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
        if _path not in sys.path:
            sys.path.insert(0, _path)
    from common import (  # noqa: E402
        ACTION_COUNT,
        DIRECTIONS,
        GRID_SIZE,
        HEART_NAMES,
        HEART_TYPES,
        MAX_STEPS,
        OBSTACLE_COUNT,
        GridWorld,
        generate_obstacles,
    )
#%% --- 功能：导入共享模块（结束）---

# [26-12-10; 18:10] 删除与 common 重复的实现：_in_bounds / _next_position /
# _relative_direction / _grid_distance / _field_from / _wall_distance /
# _ray_to_set（全部继承 GridWorld）、墙段算法（改用 generate_obstacles）、
# _path_distance 的 BFS（构造 blocked 后调 _grid_distance）、
# action_for_absolute_direction 的内部实现（薄包装 _action_for_direction）。


#%% --- 功能：多智能体常量 --- [26-12-10; 18:05]
AGENT_COUNT = 2
SNAKE_LABELS = ("A", "B")
OPPONENT = (1, 0)
MIN_SPAWN_DISTANCE = 16
ACTION_LABELS = ("forward", "left", "right")
#%% --- 功能：多智能体常量（结束）---


#%% --- 功能：数据结构 --- [26-12-10; 18:05]
@dataclass
class SnakeState:
    """一条蛇的完整状态。"""

    body: list[tuple[int, int]]
    direction: int
    alive: bool = True
    score: int = 0
    steps_since_score: int = 0
    pending_growth: int = 0
    revisits: int = 0
    hearts: int = 0
    kills: int = 0
    cause: str | None = None
    last_event: str = "reset"
    death_step: int | None = None
    death_position: tuple[int, int] | None = None
    visit_step: dict[tuple[int, int], int] = field(default_factory=dict)
    target_deadline: int = 0
    target_step_start: int = 0


@dataclass(frozen=True)
class DuelStepResult:
    """一步同时行动的结果。"""

    observations: tuple[np.ndarray, np.ndarray]
    joint_state: np.ndarray
    rewards: tuple[float, float]
    done: bool
    info: dict
#%% --- 功能：数据结构（结束）---


#%% --- 功能：状态维度定义 --- [26-12-10; 18:05]
LOCAL_FEATURE_NAMES = (
    # 三向射线：墙 / 自己身体 / 对方身体
    "wall_forward", "wall_left", "wall_right",
    "own_body_forward", "own_body_left", "own_body_right",
    "enemy_body_forward", "enemy_body_left", "enemy_body_right",
    # 心形目标
    "heart_forward", "heart_left",
    "heart_type_red", "heart_type_pink", "heart_type_big",
    "heart_life", "heart_distance",
    # 双方关系
    "enemy_head_distance",
    "enemy_dir_relative_forward", "enemy_dir_relative_right",
    "enemy_dir_relative_back", "enemy_dir_relative_left",
    "length_ratio_self", "length_ratio_enemy", "length_advantage",
    "score_ratio_self", "score_ratio_enemy", "score_advantage",
    # 时间 / 存活
    "step_ratio", "no_score_ratio", "deadline_ratio", "overdue",
    "alive_self", "alive_enemy",
    # 三个动作的即时后果
    "danger_forward", "danger_left", "danger_right",
    "body_hit_forward", "body_hit_left", "body_hit_right",
    "head_on_forward", "head_on_left", "head_on_right",
    "heart_proj_forward", "heart_proj_left", "heart_proj_right",
)
LOCAL_STATE_DIM = len(LOCAL_FEATURE_NAMES)  # 45
JOINT_EXTRA_FEATURE_NAMES = (
    "head_delta_forward", "head_delta_lateral",
    "head_distance", "score_difference",
)
JOINT_STATE_DIM = AGENT_COUNT * LOCAL_STATE_DIM + len(
    JOINT_EXTRA_FEATURE_NAMES)  # 94
#%% --- 功能：状态维度定义（结束）---


#%% --- 功能：双蛇基础环境初始化与重置 --- [26-12-10; 18:05]
class MultiSnakeEnv(GridWorld):
    """双蛇基础环境：只提供出生点、障碍/心形生成、截止、BFS 与通用工具。

    状态编码、动作结算、奖励与 info 由子类 ``DuelEnv`` 提供。
    """

    def __init__(
        self,
        grid_size=GRID_SIZE,
        obstacle_count=OBSTACLE_COUNT,
        max_steps=MAX_STEPS,
        seed=0,
        step_penalty=-0.01,
        combat_penalty=-2.0,
        reward_shaping=True,
        max_no_progress=180,
        min_spawn_distance=MIN_SPAWN_DISTANCE,
        deadline_factor=1.5,
        deadline_margin=15,
        deadline_penalty=0.02,
        deadline_grace=40,
        revisit_window=40,
        revisit_penalty=0.05,
        single_death_ends_round=False,
    ):
        if grid_size < 9:
            raise ValueError("grid_size 至少为 9（否则无法保证初始距离 16）")
        if obstacle_count < 0:
            raise ValueError("obstacle_count 不能为负")
        if 2 * (grid_size - 3) < min_spawn_distance:
            raise ValueError(
                f"grid_size={grid_size} 无法容纳曼哈顿距离 "
                f"{min_spawn_distance} 的两条蛇")

        super().__init__(grid_size, obstacle_count,
                         rng=np.random.default_rng(seed))
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.combat_penalty = float(combat_penalty)
        self.reward_shaping = bool(reward_shaping)
        self.max_no_progress = int(max_no_progress)
        self.min_spawn_distance = int(min_spawn_distance)
        self.deadline_factor = float(deadline_factor)
        self.deadline_margin = int(deadline_margin)
        self.deadline_penalty = float(deadline_penalty)
        self.deadline_grace = int(deadline_grace)
        self.revisit_window = int(revisit_window)
        self.revisit_penalty = float(revisit_penalty)
        self.single_death_ends_round = bool(single_death_ends_round)

        weights = np.array(
            [HEART_TYPES[name]["weight"] for name in HEART_NAMES],
            dtype=np.float64,
        )
        self.heart_probabilities = weights / weights.sum()

        self.reset()

    def reset(self, seed=None):
        """重新开一局（重新生成地图、出生点和第一颗心）。"""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.steps = 0
        self.done = False
        self.last_event = "reset"
        self.events: list[tuple[int, str, str]] = []
        self.death_causes: dict[str, int] = {}
        # [26-12-10; 18:05] 保留旧 reset 每局重建 _field_cache 的一行：障碍图
        # 每局重生成，复用上一局的距离场会改变轨迹（旧实现同样每局清空）。
        self._field_cache = {}
        self._effect_cache: dict[tuple[int, int], dict] = {}
        self._local_cache: dict[int, np.ndarray] = {}
        self._joint_cache: np.ndarray | None = None

        self.snakes = self._place_snakes()
        self.target = None
        self.target_type = None
        self.target_remaining = None
        self._spawn_target()

        self._invalidate()
        return self.observations()
#%% --- 功能：双蛇基础环境初始化与重置（结束）---


#%% --- 功能：墙段生成与出生点 --- [26-12-10; 18:05]
    def _generate_obstacles(self) -> set[tuple[int, int]]:
        """生成墙段。

        旧实现借 ``SnakeEnv._generate_obstacles`` 生成墙段，因此沿用了它的
        出生区屏蔽（中心行 ±2、左侧 0..中心+5 列）；这里显式保留该屏蔽，
        墙段算法本身交给 ``common.generate_obstacles``。
        """
        forbidden = set()
        center = self.grid_size // 2
        for row in range(max(0, center - 2), min(self.grid_size, center + 3)):
            for col in range(0, min(self.grid_size, center + 6)):
                forbidden.add((row, col))
        return generate_obstacles(
            self.grid_size, self.obstacle_count, self.rng, forbidden)

    def _place_snakes(self) -> list[SnakeState]:
        """反复重生成地图，直到找到满足初始距离的出生点。"""
        for map_attempt in range(32):
            self.obstacles = self._generate_obstacles()
            for _ in range(400):
                pair = self._sample_spawn_pair()
                if pair is None:
                    continue
                body_a, body_b, distance, direction_a, direction_b = pair
                self.spawn_distance = distance
                return [
                    SnakeState(body=body_a, direction=direction_a),
                    SnakeState(body=body_b, direction=direction_b),
                ]

        # 兜底出生点：真正的对角相向，保证小网格也能满足曼哈顿距离 ≥ 16。
        # A 朝左、身体向右；B 朝右、身体向左，两蛇沿对角线面对面。
        self.obstacles = set()
        margin = 1
        head_a = (margin, margin)
        head_b = (self.grid_size - margin - 1,
                  self.grid_size - margin - 1)
        body_a = [(head_a[0], head_a[1] + offset) for offset in range(3)]
        body_b = [(head_b[0], head_b[1] - offset) for offset in range(3)]
        self.spawn_distance = abs(head_a[0] - head_b[0]) + abs(
            head_a[1] - head_b[1])
        return [
            SnakeState(body=body_a, direction=3),
            SnakeState(body=body_b, direction=1),
        ]

    def _sample_spawn_pair(self):
        """随机抽一对“头对头、身体不重叠、相互可达”的出生点。"""
        grid = self.grid_size
        # 小网格收紧边距，否则可选范围不足以拉开 16 格。
        margin = 3 if grid >= 20 else (2 if grid >= 15 else 1)
        for _ in range(400):
            base = int(self.rng.integers(0, 4))
            direction_a = base
            direction_b = (base + 2) % 4
            row_a = int(self.rng.integers(margin, grid - margin))
            col_a = int(self.rng.integers(margin, grid - margin))
            row_b = int(self.rng.integers(margin, grid - margin))
            col_b = int(self.rng.integers(margin, grid - margin))
            if abs(row_a - row_b) + abs(col_a - col_b) < self.min_spawn_distance:
                continue
            body_a = self._body_behind(
                (row_a, col_a), direction_a, 3)
            body_b = self._body_behind(
                (row_b, col_b), direction_b, 3)
            if body_a is None or body_b is None:
                continue
            cells_a, cells_b = set(body_a), set(body_b)
            if cells_a & cells_b:
                continue
            if cells_a & self.obstacles or cells_b & self.obstacles:
                continue
            if min(
                abs(a[0] - b[0]) + abs(a[1] - b[1])
                for a in body_a
                for b in body_b
            ) < 2:
                continue
            blocked = set(self.obstacles)
            blocked.update(body_a[:-1])
            blocked.update(body_b[:-1])
            if self._grid_distance(
                    body_a[0], body_b[0], blocked) >= grid * grid:
                continue
            return (
                body_a,
                body_b,
                abs(row_a - row_b) + abs(col_a - col_b),
                int(direction_a),
                int(direction_b),
            )
        return None

    def _body_behind(self, head, direction, length):
        """给定蛇头与朝向，向后延伸出连续身体；越界返回 None。"""
        dr, dc = DIRECTIONS[direction]
        body = []
        for offset in range(length):
            row = head[0] - dr * offset
            col = head[1] - dc * offset
            if not (0 <= row < self.grid_size and 0 <= col < self.grid_size):
                return None
            body.append((row, col))
        return body
#%% --- 功能：墙段生成与出生点（结束）---


#%% --- 功能：心形目标生成与动态截止 --- [26-12-10; 18:05]
    def _free_cells(self) -> list[tuple[int, int]]:
        occupied = set(self.obstacles)
        for snake in self.snakes:
            if snake.alive:
                occupied.update(snake.body)
        if self.target is not None:
            occupied.add(self.target)
        return [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if (row, col) not in occupied
        ]

    def _spawn_target(self, heart_type=None):
        """在两条蛇都能到达的空格上生成共享心形目标。"""
        if not any(snake.alive for snake in self.snakes):
            self.target = None
            self.target_type = None
            self.target_remaining = None
            return None

        free = self._free_cells()
        if not free:
            self.target = None
            self.target_type = None
            self.target_remaining = None
            self.done = True
            return None

        # 优先选择两条活蛇都能到达的格子；否则退化为任意空格。
        reachable_flags = []
        for index, snake in enumerate(self.snakes):
            if snake.alive:
                field = self._field_from(self._head(index))
                reachable_flags.append(field)
        candidates = []
        for cell in free:
            if all(field[cell] < self.grid_size * self.grid_size
                   for field in reachable_flags):
                candidates.append(cell)
        pool = candidates or free

        if heart_type is None:
            heart_type = str(self.rng.choice(
                HEART_NAMES, p=self.heart_probabilities))
        self.target = pool[int(self.rng.integers(len(pool)))]
        self.target_type = heart_type
        self.target_remaining = HEART_TYPES[heart_type]["lifetime"]
        self._update_deadlines()
        return self.target

    def _update_deadlines(self):
        """每个智能体各自按“蛇头→心”的最短 BFS 距离设置动态截止。"""
        far = self.grid_size * self.grid_size
        for index, snake in enumerate(self.snakes):
            if not snake.alive:
                continue
            if self.target is None:
                distance = 0
            else:
                distance = self._path_distance(
                    self._head(index), self.target)
            if distance >= far:
                distance = self.grid_size * 2
            snake.target_deadline = max(
                10,
                int(self.deadline_factor * distance) + self.deadline_margin,
            )
            snake.target_step_start = self.steps

    def _overdue(self, snake: SnakeState) -> int:
        return max(
            0,
            self.steps - snake.target_step_start - snake.target_deadline,
        )
#%% --- 功能：心形目标生成与动态截止（结束）---


#%% --- 功能：蛇头、碰撞与方向 --- [26-12-10; 18:05]
    def _head(self, agent) -> tuple[int, int]:
        snake = self.snakes[int(agent)]
        if snake.body:
            return snake.body[0]
        return snake.death_position or (0, 0)

    def _self_collision_cause(self, agent, position):
        """返回 ``wall`` / ``obstacle`` / ``self``；安全时返回 None。"""
        if not self._in_bounds(position):
            return "wall"
        if position in self.obstacles:
            return "obstacle"
        snake = self.snakes[int(agent)]
        # 移动时去掉身体末格；正在增长时不去掉，末格仍算身体。
        body = snake.body[:-1] if snake.pending_growth == 0 else snake.body
        return "self" if position in body else None

    def action_for_absolute_direction(self, agent, target_direction):
        """把绝对方向转成该蛇的相对动作；反向返回 None。"""
        return self._action_for_direction(
            self.snakes[int(agent)].direction, target_direction)

    def _path_distance(self, start, goal) -> int:
        """按移动后的身体计算遮挡时的最短距离。"""
        blocked = set(self.obstacles)
        for snake in self.snakes:
            if not snake.alive:
                continue
            body = snake.body[:-1] if snake.pending_growth == 0 else snake.body
            blocked.update(body)
        return self._grid_distance(start, goal, blocked)
#%% --- 功能：蛇头、碰撞与方向（结束）---


#%% --- 功能：状态缓存与特征工具 --- [26-12-10; 18:05]
    def _invalidate(self):
        self._effect_cache.clear()
        self._local_cache.clear()
        self._joint_cache = None

    @staticmethod
    def _clip01(value) -> float:
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _clip_signed(value) -> float:
        return float(np.clip(value, -1.0, 1.0))

    def _ego_delta(self, head, cell, direction):
        """把绝对位移转成 (前, 右) 两个自我中心坐标。"""
        if cell is None:
            return 0.0, 0.0
        dr = cell[0] - head[0]
        dc = cell[1] - head[1]
        forward = DIRECTIONS[direction]
        right = DIRECTIONS[(direction + 1) % 4]
        return (
            dr * forward[0] + dc * forward[1],
            dr * right[0] + dc * right[1],
        )

    def _make_result(self, rewards) -> DuelStepResult:
        self._invalidate()
        observations = self.observations()
        joint = self.joint_state()
        return DuelStepResult(
            observations=observations,
            joint_state=joint,
            rewards=(float(rewards[0]), float(rewards[1])),
            done=bool(self.done),
            info=self.info(),
        )
#%% --- 功能：状态缓存与特征工具（结束）---


#%% --- 功能：双蛇统计信息 --- [26-12-10; 18:05]
    def info(self) -> dict:
        agents = []
        for index, snake in enumerate(self.snakes):
            agents.append({
                "label": SNAKE_LABELS[index],
                "alive": bool(snake.alive),
                "score": int(snake.score),
                "length": int(len(snake.body)),
                "direction": int(snake.direction),
                "head": list(self._head(index)) if snake.alive else None,
                "cause": snake.cause,
                "last_event": snake.last_event,
                "steps_since_score": int(snake.steps_since_score),
                "deadline": int(snake.target_deadline),
                "overdue": int(self._overdue(snake)),
                "revisits": int(snake.revisits),
                "hearts": int(snake.hearts),
                "kills": int(snake.kills),
                "pending_growth": int(snake.pending_growth),
            })
        return {
            "steps": int(self.steps),
            "done": bool(self.done),
            "target": list(self.target) if self.target is not None else None,
            "target_type": self.target_type,
            "target_remaining": self.target_remaining,
            "event": self.last_event,
            "events": self.events[-12:],
            "spawn_distance": int(getattr(self, "spawn_distance", 0)),
            "agents": agents,
            "death_causes": dict(self.death_causes),
        }
#%% --- 功能：双蛇统计信息（结束）---


#%% --- 功能：可配奖励参数 --- [26-12-10; 18:05]
@dataclass
class DuelRewardConfig:
    """分数规则与训练奖励参数。

    ``alpha`` / ``beta`` 控制撞身体后的分数转移；``head_on_loss`` 和
    ``wall_loss`` 控制头对头、撞墙/自己的分数损失。训练奖励中的
    ``score_reward_scale`` 若大于 0，会把实际分数转移也加进 reward。
    """

    alpha: float = 0.5
    beta: float = 0.5
    head_on_loss: float = 0.5
    wall_loss: float = 0.5
    body_hit_loss: float = 0.5
    winner_gain_cap: int | None = None

    score_reward_scale: float = 0.0
    step_penalty: float = -0.01
    combat_penalty: float = -1.0
    body_hit_penalty: float = -1.0
    body_hit_bonus: float = 1.0
    head_on_penalty: float = -1.0
    wall_penalty: float = -1.0
    mutual_body_penalty: float = -1.0
    heart_reward_scale: float = 1.0
    shaping_scale: float = 0.03
    revisit_penalty: float = 0.05
    deadline_penalty: float = 0.02
    no_progress_penalty: float = 0.5
    timeout_penalty: float = 0.2

    def validate(self) -> None:
        for name in ("alpha", "beta", "head_on_loss", "wall_loss",
                     "body_hit_loss"):
            value = float(getattr(self, name))
            if value < 0 or value > 1:
                raise ValueError(f"{name} 必须在 [0, 1]，当前 {value}")
        if self.winner_gain_cap is not None and self.winner_gain_cap < 0:
            raise ValueError("winner_gain_cap 不能为负")
        if self.score_reward_scale < 0:
            raise ValueError("score_reward_scale 不能为负")
#%% --- 功能：可配奖励参数（结束）---


#%% --- 功能：45 维局部状态 --- [26-12-10; 18:05]
class DuelEnv(MultiSnakeEnv):
    """94 维联合状态的同步双蛇环境。"""

    local_state_dim = LOCAL_STATE_DIM
    joint_state_dim = JOINT_STATE_DIM

    def __init__(
        self,
        grid_size=GRID_SIZE,
        obstacle_count=OBSTACLE_COUNT,
        max_steps=MAX_STEPS,
        seed=0,
        reward_config: DuelRewardConfig | None = None,
        single_death_ends_round=True,
        **kwargs,
    ):
        self.reward_config = reward_config or DuelRewardConfig()
        self.reward_config.validate()
        super().__init__(
            grid_size=grid_size,
            obstacle_count=obstacle_count,
            max_steps=max_steps,
            seed=seed,
            single_death_ends_round=single_death_ends_round,
            **kwargs,
        )

    def local_state(self, agent) -> np.ndarray:
        """返回该蛇的 45 维自我中心观测。"""
        agent = int(agent)
        cached = self._local_cache.get(agent)
        if cached is not None:
            return cached

        me = self.snakes[agent]
        enemy = self.snakes[OPPONENT[agent]]
        grid = self.grid_size
        scale = float(2 * grid - 2)
        head = self._head(agent)
        direction = me.direction
        enemy_head = self._head(OPPONENT[agent]) if enemy.alive else None
        # body[1:] 是除蛇头外的整条身体。
        enemy_body = set(enemy.body[1:]) if enemy.alive else set()
        own_body = set(me.body[1:]) if me.alive else set()

        features: dict[str, float] = {}
        relative_directions = (
            ("forward", direction),
            ("left", (direction - 1) % 4),
            ("right", (direction + 1) % 4),
        )
        for label, ray_direction in relative_directions:
            features[f"wall_{label}"] = self._clip01(
                self._wall_distance(head, ray_direction) / grid)
            own_steps = self._ray_to_set(
                head, ray_direction, own_body,
                self.obstacles | enemy_body,
            )
            features[f"own_body_{label}"] = self._clip01(
                (grid if own_steps is None else own_steps) / grid)
            enemy_steps = self._ray_to_set(
                head, ray_direction, enemy_body,
                self.obstacles | own_body,
            )
            features[f"enemy_body_{label}"] = self._clip01(
                (grid if enemy_steps is None else enemy_steps) / grid)

        heart_forward, heart_right = self._ego_delta(
            head, self.target, direction)
        features["heart_forward"] = self._clip_signed(
            heart_forward / max(1, grid - 1))
        features["heart_left"] = self._clip_signed(
            -heart_right / max(1, grid - 1))
        for feature_name, heart_name in (
            ("heart_type_red", "red"),
            ("heart_type_pink", "pink"),
            ("heart_type_big", "big_red"),
        ):
            features[feature_name] = (
                1.0 if self.target_type == heart_name else 0.0)
        lifetime = (
            HEART_TYPES[self.target_type]["lifetime"]
            if self.target_type in HEART_TYPES else None)
        features["heart_life"] = (
            self._clip01(float(self.target_remaining) / float(lifetime))
            if self.target_remaining is not None and lifetime else 1.0)
        heart_field = self._field_from(self.target)
        features["heart_distance"] = (
            1.0 if heart_field is None
            else self._clip01(float(heart_field[head]) / scale))

        features["enemy_head_distance"] = (
            1.0 if enemy_head is None
            else self._clip01(
                (abs(enemy_head[0] - head[0])
                 + abs(enemy_head[1] - head[1])) / grid))
        relative = (
            (enemy.direction - direction) % 4 if enemy.alive else 0)
        for index, suffix in enumerate(
                ("forward", "right", "back", "left")):
            features[f"enemy_dir_relative_{suffix}"] = (
                1.0 if relative == index else 0.0)
        features["length_ratio_self"] = self._clip01(len(me.body) / grid)
        features["length_ratio_enemy"] = self._clip01(
            len(enemy.body) / grid if enemy.alive else 0.0)
        features["length_advantage"] = self._clip_signed(
            (len(me.body) - (len(enemy.body) if enemy.alive else 0)) / grid)
        features["score_ratio_self"] = self._clip01(me.score / 100.0)
        features["score_ratio_enemy"] = self._clip01(
            enemy.score / 100.0 if enemy.alive else 0.0)
        features["score_advantage"] = self._clip_signed(
            (me.score - (enemy.score if enemy.alive else 0)) / 100.0)

        features["step_ratio"] = self._clip01(self.steps / self.max_steps)
        features["no_score_ratio"] = self._clip01(
            me.steps_since_score / max(1, self.max_no_progress))
        deadline_ratio = (
            (me.target_deadline - (self.steps - me.target_step_start))
            / max(1, me.target_deadline))
        features["deadline_ratio"] = self._clip_signed(deadline_ratio)
        features["overdue"] = 1.0 if deadline_ratio < 0 else 0.0
        features["alive_self"] = 1.0 if me.alive else 0.0
        features["alive_enemy"] = 1.0 if enemy.alive else 0.0

        for action, label in enumerate(ACTION_LABELS):
            effects = self.action_effects(agent, action)
            features[f"danger_{label}"] = 1.0 if effects["danger"] else 0.0
            features[f"body_hit_{label}"] = (
                1.0 if effects["body_hit"] else 0.0)
            features[f"head_on_{label}"] = (
                1.0 if effects["head_on"] else 0.0)
            features[f"heart_proj_{label}"] = effects["heart_projection"]

        state = np.asarray(
            [features[name] for name in LOCAL_FEATURE_NAMES],
            dtype=np.float32,
        )
        assert state.shape == (LOCAL_STATE_DIM,)
        self._local_cache[agent] = state
        return state

    def observations(self):
        return self.local_state(0), self.local_state(1)

    def joint_state(self) -> np.ndarray:
        """94 维联合状态：A 局部 + B 局部 + 4 个全局交互特征。"""
        if self._joint_cache is not None:
            return self._joint_cache
        head_a = self._head(0)
        head_b = self._head(1)
        forward_a = DIRECTIONS[self.snakes[0].direction]
        right_a = DIRECTIONS[(self.snakes[0].direction + 1) % 4]
        dr = head_a[0] - head_b[0]
        dc = head_a[1] - head_b[1]
        extras = np.asarray([
            self._clip_signed(
                (dr * forward_a[0] + dc * forward_a[1]) / self.grid_size),
            self._clip_signed(
                (dr * right_a[0] + dc * right_a[1]) / self.grid_size),
            self._clip01(
                (abs(dr) + abs(dc)) / (2 * self.grid_size - 2)),
            self._clip_signed(
                (self.snakes[0].score - self.snakes[1].score) / 100.0),
        ], dtype=np.float32)
        joint = np.concatenate([
            self.local_state(0), self.local_state(1), extras,
        ]).astype(np.float32, copy=False)
        assert joint.shape == (JOINT_STATE_DIM,)
        self._joint_cache = joint
        return joint
#%% --- 功能：45 维局部状态（结束）---


#%% --- 功能：动作后果与启发式 --- [26-12-10; 18:05]
    def action_effects(self, agent, action):
        agent = int(agent)
        action = int(action)
        key = (agent, action)
        cached = self._effect_cache.get(key)
        if cached is not None:
            return cached
        snake = self.snakes[agent]
        enemy = self.snakes[OPPONENT[agent]]
        if not snake.alive:
            effects = {
                "action": action, "direction": snake.direction,
                "next": None, "danger": True, "danger_cause": "dead",
                "body_hit": False, "head_on": False, "heart_hit": False,
                "heart_projection": 1.0, "free_neighbors": 0, "alive": False,
            }
            self._effect_cache[key] = effects
            return effects

        direction = self._relative_direction(snake.direction, action)
        head = self._head(agent)
        nxt = self._next_position(head, direction)
        cause = self._self_collision_cause(agent, nxt)
        enemy_head = (
            enemy.body[0] if enemy.alive and enemy.body else None)
        enemy_body = set(enemy.body[1:]) if enemy.alive else set()
        body_hit = bool(nxt in enemy_body)
        head_on = bool(enemy_head is not None and nxt == enemy_head)
        heart_hit = bool(self.target is not None and nxt == self.target)

        field = self._field_from(self.target)
        scale = float(2 * self.grid_size - 2)
        if (field is None or not self._in_bounds(nxt)
                or nxt in self.obstacles):
            heart_projection = 1.0
        else:
            heart_projection = min(1.0, float(field[nxt]) / scale)

        free_neighbors = 0
        own_body_for_move = (
            set(snake.body[:-1]) if snake.pending_growth == 0
            else set(snake.body))
        for test_direction in range(4):
            cell = self._next_position(head, test_direction)
            if not self._in_bounds(cell):
                continue
            if cell in self.obstacles or cell in own_body_for_move:
                continue
            if enemy.alive and cell in set(enemy.body):
                continue
            free_neighbors += 1

        effects = {
            "action": action, "direction": direction, "next": nxt,
            "danger": cause is not None, "danger_cause": cause,
            "body_hit": body_hit, "head_on": head_on,
            "heart_hit": heart_hit, "heart_projection": heart_projection,
            "free_neighbors": free_neighbors, "alive": True,
        }
        self._effect_cache[key] = effects
        return effects

    def heuristic_scores(self, agent) -> np.ndarray:
        """安全 + 吃心 + 堵对方路线的启发式基线。"""
        scores = np.zeros(ACTION_COUNT, dtype=np.float64)
        for action in range(ACTION_COUNT):
            effects = self.action_effects(agent, action)
            score = 0.0
            if effects["danger"]:
                score -= 12.0
            if effects["body_hit"]:
                score -= 10.0
            if effects["head_on"]:
                score -= 10.0
            if effects["heart_hit"]:
                score += 6.0
            score -= 4.0 * float(effects["heart_projection"])
            score += 0.05 * float(effects["free_neighbors"])
            scores[action] = score
        return scores

    def heuristic_action(self, agent=0) -> int:
        if not self.snakes[int(agent)].alive:
            return 0
        return int(np.argmax(self.heuristic_scores(int(agent))))

    def random_action(self, agent=0, rng=None) -> int:
        rng = rng or np.random.default_rng()
        return int(rng.integers(0, ACTION_COUNT))
#%% --- 功能：动作后果与启发式（结束）---


#%% --- 功能：出局与同步结算 --- [26-12-10; 18:05]
    def _kill(self, agent, cause, halve=True, ratio=None):
        """按比例扣分并清除身体；返回失去的分数。"""
        snake = self.snakes[int(agent)]
        if not snake.alive:
            return 0
        if ratio is None:
            ratio = 0.5 if halve else 0.0
        ratio = float(max(0.0, min(1.0, ratio)))
        if snake.body:
            snake.death_position = snake.body[0]
        lost = int(max(0, snake.score) * ratio)
        snake.score -= lost
        snake.alive = False
        snake.body = []
        snake.cause = cause
        snake.last_event = cause
        snake.death_step = self.steps
        snake.visit_step.clear()
        self.death_causes[cause] = self.death_causes.get(cause, 0) + 1
        self.events.append((self.steps, SNAKE_LABELS[int(agent)], cause))
        return lost

    def step(self, actions: Sequence[int]) -> DuelStepResult:
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset()")
        actions = tuple(int(action) for action in actions)
        if len(actions) != AGENT_COUNT:
            raise ValueError("需要恰好两个动作 (A, B)")
        if any(action < 0 or action >= ACTION_COUNT for action in actions):
            raise ValueError("每个动作只能是 0、1、2")

        cfg = self.reward_config
        self.steps += 1
        self._invalidate()
        self.last_event = "move"
        rewards = [0.0, 0.0]
        alive_start = [snake.alive for snake in self.snakes]
        heads = [self._head(0), self._head(1)]
        old_target = self.target
        old_distances: list[float | None] = [None, None]
        if self.reward_shaping and old_target is not None:
            old_field = self._field_from(old_target)
            for index in (0, 1):
                if alive_start[index]:
                    old_distances[index] = float(old_field[heads[index]])

        next_heads: list[tuple[int, int] | None] = [None, None]
        for index, snake in enumerate(self.snakes):
            if not snake.alive:
                continue
            snake.direction = self._relative_direction(
                snake.direction, actions[index])
            next_heads[index] = self._next_position(
                heads[index], snake.direction)
            rewards[index] += cfg.step_penalty

        # 1) 头对头：同格或互换蛇头格。
        head_on = (
            alive_start[0] and alive_start[1]
            and (next_heads[0] == next_heads[1]
                 or (next_heads[0] == heads[1]
                     and next_heads[1] == heads[0]))
        )
        if head_on:
            for index in (0, 1):
                self._kill(index, "head_on", ratio=cfg.head_on_loss)
                rewards[index] += cfg.head_on_penalty
            self.last_event = "head_on"
            self.done = True
            return self._make_result(rewards)

        # 2) 撞墙 / 障碍 / 自己。
        for index in (0, 1):
            if not alive_start[index] or not self.snakes[index].alive:
                continue
            cause = self._self_collision_cause(index, next_heads[index])
            if cause is not None:
                self._kill(index, cause, ratio=cfg.wall_loss)
                rewards[index] += cfg.wall_penalty
                self.last_event = cause

        # 3) 撞对方身体：只在两条蛇本步都还活着时结算。
        if all(snake.alive for snake in self.snakes):
            # 按“t=1 的身体”判定：先算出双方移动后的 body；
            # 本步吃心或还有 pending_growth 时身体不缩短，否则去掉身体末格。
            post_bodies = [None, None]
            for index, snake in enumerate(self.snakes):
                next_head = next_heads[index]
                if next_head is None:
                    continue
                eats_heart = (
                    self.target is not None and next_head == self.target)
                body_stays = eats_heart or snake.pending_growth > 0
                if body_stays:
                    post_bodies[index] = [next_head] + list(snake.body)
                else:
                    post_bodies[index] = [next_head] + list(snake.body[:-1])

            cells_a = set(post_bodies[0][1:])
            cells_b = set(post_bodies[1][1:])
            body_hit = [
                bool(next_heads[0] in cells_b),
                bool(next_heads[1] in cells_a),
            ]
            if body_hit[0] and body_hit[1]:
                for index in (0, 1):
                    self._kill(index, "mutual_body_hit",
                               ratio=cfg.body_hit_loss)
                    rewards[index] += cfg.mutual_body_penalty
                self.last_event = "mutual_body_hit"
                self.done = True
                return self._make_result(rewards)

            for index in (0, 1):
                if not body_hit[index] or not self.snakes[index].alive:
                    continue
                other = OPPONENT[index]
                attacker = self.snakes[index]
                defender = self.snakes[other]
                score_before = max(0, attacker.score)
                # 单方撞身体用 alpha，双方互撞才用 body_hit_loss。
                lost = self._kill(index, "body_hit", ratio=cfg.alpha)
                gain = int(max(0, score_before) * cfg.beta)
                if cfg.winner_gain_cap is not None:
                    gain = min(gain, int(cfg.winner_gain_cap))
                defender.score += gain
                defender.kills += 1
                rewards[index] += cfg.body_hit_penalty
                rewards[other] += cfg.body_hit_bonus
                if cfg.score_reward_scale > 0:
                    rewards[index] -= lost / cfg.score_reward_scale
                    rewards[other] += gain / cfg.score_reward_scale
                attacker.last_event = "body_hit"
                self.events.append(
                    (self.steps, SNAKE_LABELS[index], "body_hit"))
                self.last_event = "body_hit"

        # 4) 幸存者移动、吃心、身体增长 / 缩短。
        ate_heart = False
        heart_grown = [False, False]
        for index, snake in enumerate(self.snakes):
            if not snake.alive:
                continue
            new_head = next_heads[index]
            previous_visit = snake.visit_step.get(new_head)
            if (previous_visit is not None
                    and self.steps - previous_visit <= self.revisit_window):
                snake.revisits += 1
                rewards[index] -= cfg.revisit_penalty
            snake.visit_step[new_head] = self.steps

            snake.body.insert(0, new_head)
            snake.steps_since_score += 1
            snake.last_event = "move"

            if self.target is not None and new_head == self.target:
                config = HEART_TYPES[self.target_type]
                snake.score += int(config["score"])
                snake.steps_since_score = 0
                snake.hearts += 1
                snake.pending_growth += max(0, int(config["grow"]) - 1)
                rewards[index] += float(config["reward"]) * cfg.heart_reward_scale
                snake.last_event = str(self.target_type)
                self.last_event = str(self.target_type)
                self.events.append(
                    (self.steps, SNAKE_LABELS[index], str(self.target_type)))
                ate_heart = True
                heart_grown[index] = True

            if heart_grown[index]:
                continue
            if snake.pending_growth > 0:
                snake.pending_growth -= 1
            else:
                snake.body.pop()

        if ate_heart:
            self._spawn_target()
        elif self.target is not None and self.target_remaining is not None:
            self.target_remaining -= 1
            if self.target_remaining <= 0:
                self.last_event = "expired"
                self._spawn_target()

        # 5) 路径塑形：只对心做势函数，避免改变博弈。
        if (self.reward_shaping and old_target is not None
                and self.target == old_target):
            field = self._field_from(old_target)
            for index, snake in enumerate(self.snakes):
                if not snake.alive or old_distances[index] is None:
                    continue
                new_distance = float(field[snake.body[0]])
                rewards[index] += float(np.clip(
                    cfg.shaping_scale
                    * (old_distances[index] - new_distance),
                    -cfg.shaping_scale, cfg.shaping_scale))

        # 6) 动态截止、连续未得分、最大步数。
        if not self.done:
            for index, snake in enumerate(self.snakes):
                if not snake.alive:
                    continue
                overdue = self._overdue(snake)
                if overdue > 0:
                    rewards[index] -= cfg.deadline_penalty
                    if overdue >= self.deadline_grace:
                        self._kill(index, "deadline", ratio=0.0)
                        rewards[index] -= 0.5
                        self.last_event = "deadline"

        for index, snake in enumerate(self.snakes):
            if (snake.alive
                    and snake.steps_since_score >= self.max_no_progress):
                self._kill(index, "no_progress", ratio=0.0)
                rewards[index] -= cfg.no_progress_penalty
                self.last_event = "no_progress"

        if not self.done and self.steps >= self.max_steps:
            self.done = True
            self.last_event = "timeout"
            for index, snake in enumerate(self.snakes):
                if snake.alive:
                    rewards[index] -= cfg.timeout_penalty

        if not any(snake.alive for snake in self.snakes):
            self.done = True
        if self.single_death_ends_round and any(
                not snake.alive for snake in self.snakes):
            self.done = True

        return self._make_result(rewards)
#%% --- 功能：出局与同步结算（结束）---


#%% --- 功能：双蛇 info 统计 --- [26-12-10; 18:05]
    def info(self) -> dict:
        payload = super().info()
        payload["local_dim"] = LOCAL_STATE_DIM
        payload["joint_dim"] = JOINT_STATE_DIM
        payload["reward_config"] = {
            "alpha": self.reward_config.alpha,
            "beta": self.reward_config.beta,
            "head_on_loss": self.reward_config.head_on_loss,
            "wall_loss": self.reward_config.wall_loss,
            "body_hit_loss": self.reward_config.body_hit_loss,
            "winner_gain_cap": self.reward_config.winner_gain_cap,
        }
        return payload
#%% --- 功能：双蛇 info 统计（结束）---


#%% --- 功能：常用基线 --- [26-12-10; 18:05]
def random_action(env: DuelEnv, agent: int, rng=None) -> int:
    if not env.snakes[int(agent)].alive:
        return 0
    rng = rng if rng is not None else np.random.default_rng()
    return int(rng.integers(0, ACTION_COUNT))


def heuristic_action(env: DuelEnv, agent: int = 0) -> int:
    return env.heuristic_action(agent)
#%% --- 功能：常用基线（结束）---


#%% --- 功能：奖励参数与命令行 --- [26-12-10; 18:05]
# [26-12-10; 18:05] 这三个函数原先在 multi-agent/common.py，属于双蛇公开 API；
# 按“双蛇环境自带奖励配置”的约定放进本文件，语义与原实现相同。
def add_reward_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="撞人者失去自己分数的比例")
    parser.add_argument("--beta", type=float, default=0.5,
                        help="被撞者获得撞人者分数的比例")
    parser.add_argument("--head-on-loss", type=float, default=0.5)
    parser.add_argument("--wall-loss", type=float, default=0.5)
    parser.add_argument("--body-hit-loss", type=float, default=0.5,
                        help="双方同时撞身体时各自损失比例")
    parser.add_argument("--winner-gain-cap", type=int, default=-1,
                        help="被撞者单次得分上限；-1 表示不封顶")
    parser.add_argument("--score-reward-scale", type=float, default=0.0,
                        help=">0 时把实际分数转移也加进训练奖励")
    parser.add_argument("--step-penalty", type=float, default=-0.01)
    parser.add_argument("--body-hit-penalty", type=float, default=-1.0)
    parser.add_argument("--body-hit-bonus", type=float, default=1.0)
    parser.add_argument("--head-on-penalty", type=float, default=-1.0)
    parser.add_argument("--wall-penalty", type=float, default=-1.0)
    parser.add_argument("--shaping-scale", type=float, default=0.03)


def reward_config_from_args(args) -> DuelRewardConfig:
    cap = None if int(args.winner_gain_cap) < 0 else int(args.winner_gain_cap)
    return DuelRewardConfig(
        alpha=float(args.alpha),
        beta=float(args.beta),
        head_on_loss=float(args.head_on_loss),
        wall_loss=float(args.wall_loss),
        body_hit_loss=float(args.body_hit_loss),
        winner_gain_cap=cap,
        score_reward_scale=float(args.score_reward_scale),
        step_penalty=float(args.step_penalty),
        body_hit_penalty=float(args.body_hit_penalty),
        body_hit_bonus=float(args.body_hit_bonus),
        head_on_penalty=float(args.head_on_penalty),
        wall_penalty=float(args.wall_penalty),
        shaping_scale=float(args.shaping_scale),
    )


def make_env(args, seed=None, reward_config=None) -> DuelEnv:
    return DuelEnv(
        grid_size=int(args.grid_size),
        obstacle_count=int(args.obstacles),
        max_steps=int(args.max_steps),
        seed=int(args.seed if seed is None else seed),
        reward_config=reward_config or reward_config_from_args(args),
        single_death_ends_round=True,
    )
#%% --- 功能：奖励参数与命令行（结束）---

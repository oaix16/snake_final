# [26-12-10; 18:05] 新建：snake_final 单蛇环境（与根目录 snake_env.py 行为逐位一致）。
"""单智能体贪吃蛇环境。

动作采用相对方向：0 = 直行，1 = 左转，2 = 右转。
不同心形目标具有不同分数、训练奖励、增长效果和生命周期。

与旧 ``snake_env.py`` 的差别只在实现：墙段生成、移动、相对方向、BFS 距离场
与路径距离全部走 ``snake_final/common.py``；状态 23 维、奖励、动态截止
（3 × d0 + 20）与回访惩罚（窗口 = 蛇长 + 10，尾巴豁免）保持不变。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#%% --- 功能：导入共享模块 --- [26-12-10; 18:05]
try:  # 包内导入：snake_final.single_snake.env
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
except ImportError:  # 直接导入：sys.path 指向 snake_final 与 single_snake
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

# [26-12-10; 18:10] 删除与 common 重复的实现：墙段算法（改用 generate_obstacles）、
# _next_position（继承 GridWorld）、_relative_direction（继承 GridWorld 的静态版）、
# _path_distance 的 BFS（构造 blocked 后调 _grid_distance）、距离场 BFS
# （_ensure_distance_field 改用 _field_from）。
# [26-12-10; 18:05] 状态 23 维 = 20 维基础特征 + 3 个动作的投影距离。
STATE_DIM = 20 + ACTION_COUNT


#%% --- 功能：截止与回访惩罚默认值 --- [26-12-10; 18:05]
# 硬截止：deadline = 3 × 目标最短 BFS 步数 + 20，到点直接终止并 −0.5。
DEFAULT_DEADLINE_FACTOR = 3.0
DEFAULT_DEADLINE_MARGIN = 20
# 回访窗口 = 蛇长 + extra；尾巴这一步让出的格子默认不算回踩。
DEFAULT_REVISIT_EXTRA = 10
DEFAULT_REVISIT_EXEMPT_TAIL = True
DEFAULT_REVISIT_PENALTY = 0.05
#%% --- 功能：截止与回访惩罚默认值（结束）---


#%% --- 功能：单步结果结构 --- [26-12-10; 18:05]
@dataclass(frozen=True)
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    info: dict
#%% --- 功能：单步结果结构（结束）---


#%% --- 功能：单蛇环境初始化与重置 --- [26-12-10; 18:05]
class SnakeEnv(GridWorld):
    """32×32 网格上的可玩贪吃蛇环境。"""

    def __init__(
        self,
        grid_size=GRID_SIZE,
        obstacle_count=OBSTACLE_COUNT,
        max_steps=MAX_STEPS,
        seed=0,
        reward_shaping=True,
        step_penalty=-0.01,
        collision_penalty=-2.0,
        max_no_progress=180,
        deadline_factor=DEFAULT_DEADLINE_FACTOR,
        deadline_margin=DEFAULT_DEADLINE_MARGIN,
        revisit_extra=DEFAULT_REVISIT_EXTRA,
        revisit_exempt_tail=DEFAULT_REVISIT_EXEMPT_TAIL,
        revisit_penalty=DEFAULT_REVISIT_PENALTY,
    ):
        if grid_size < 6:
            raise ValueError("grid_size 至少为 6")
        if obstacle_count < 0:
            raise ValueError("obstacle_count 不能为负")
        # 网格、障碍与距离场缓存由 common.GridWorld 提供。
        super().__init__(grid_size, obstacle_count,
                         rng=np.random.default_rng(seed))
        self.max_steps = int(max_steps)
        self.reward_shaping = bool(reward_shaping)
        self.step_penalty = float(step_penalty)
        self.collision_penalty = float(collision_penalty)
        self.max_no_progress = int(max_no_progress)
        self.deadline_factor = float(deadline_factor)
        self.deadline_margin = int(deadline_margin)
        self.revisit_extra = int(revisit_extra)
        self.revisit_exempt_tail = bool(revisit_exempt_tail)
        self.revisit_penalty = float(revisit_penalty)

        weights = np.array(
            [HEART_TYPES[name]["weight"] for name in HEART_NAMES],
            dtype=np.float64,
        )
        self.heart_probabilities = weights / weights.sum()
        self.reset()

    def reset(self):
        center = self.grid_size // 2
        self.direction = 1
        self.snake = [
            (center, center),
            (center, center - 1),
            (center, center - 2),
        ]
        self.obstacles = self._generate_obstacles()
        self.steps = 0
        self.score = 0
        self.steps_since_score = 0
        self.pending_growth = 0
        self.done = False
        self.last_event = "reset"
        self.target = None
        self.target_type = None
        self.target_remaining = None

        #%% --- 功能：重置回访记录与距离场 --- [26-12-10; 18:05]
        self.visit_step = {}          # 格子 -> 蛇头最近一次经过该格的步数
        self.revisits = 0             # 本局回访次数（仅用于 info 统计）
        self.distance_field = None    # 到目标的距离场，目标变化时惰性重建
        self.field_target = None      # 距离场对应的目标格子，用于检测目标是否变化
        # [26-12-10; 18:05] 旧实现每局重建距离场；障碍图每局重生成，共享缓存
        # 必须同时作废，否则会复用上一局墙图算出的距离场。
        self._field_cache.clear()
        self.target_deadline = self.deadline_margin + 10
        self.target_step_start = 0    # 当前目标生成时的步数
        #%% --- 功能：重置回访记录与距离场（结束）---

        self._spawn_target()
        return self.state()
#%% --- 功能：单蛇环境初始化与重置（结束）---


#%% --- 功能：墙段与目标生成 --- [26-12-10; 18:05]
    def _generate_obstacles(self):
        """沿用旧实现的出生区屏蔽，再把墙段交给 common.generate_obstacles。"""
        forbidden = set(self.snake)
        center = self.grid_size // 2
        for row in range(max(0, center - 2), min(self.grid_size, center + 3)):
            for col in range(0, min(self.grid_size, center + 6)):
                forbidden.add((row, col))
        return generate_obstacles(
            self.grid_size, self.obstacle_count, self.rng, forbidden)

    def _occupied(self):
        occupied = set(self.snake) | self.obstacles
        if self.target is not None:
            occupied.add(self.target)
        return occupied

    def _free_cells(self):
        occupied = self._occupied()
        return [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if (row, col) not in occupied
        ]

    def _spawn_target(self, heart_type=None):
        free_cells = self._free_cells()
        if not free_cells:
            self.target = None
            self.target_type = None
            self.target_remaining = None
            self.done = True
            return None

        if heart_type is None:
            heart_type = str(self.rng.choice(
                HEART_NAMES, p=self.heart_probabilities))
        self.target = free_cells[int(self.rng.integers(len(free_cells)))]
        self.target_type = heart_type
        lifetime = HEART_TYPES[heart_type]["lifetime"]
        self.target_remaining = lifetime

        # 目标变了，查表用的距离场必须作废，下次取状态时按新目标重建。
        self.distance_field = None
        self.field_target = None
        self._update_deadline()
        return self.target
#%% --- 功能：墙段与目标生成（结束）---


#%% --- 功能：按最短距离设定动态截止 --- [26-12-10; 18:05]
    def _update_deadline(self):
        """deadline = 3 × 蛇头到目标的 BFS 距离 + 20，至少 10 步。

        用真实最短步数当基准，所以“绕远路”必然超出截止；累计用时
        超过 deadline 就直接终止并扣 −0.5（见 step 的硬截止块）。
        """
        far = self.grid_size * self.grid_size
        if self.target is None:
            distance = 0
        else:
            distance = self._path_distance(self.snake[0], self.target)
        if distance >= far:
            distance = self.grid_size * 2
        self.target_deadline = max(
            10,
            int(self.deadline_factor * distance) + self.deadline_margin,
        )
        self.target_step_start = self.steps
#%% --- 功能：按最短距离设定动态截止（结束）---


#%% --- 功能：目标距离场与三个动作的投影距离 --- [26-12-10; 18:05]
    def _ensure_distance_field(self):
        """从目标出发的 BFS 距离场（只把障碍和边界当墙，忽略蛇身）。

        旧实现自带一份 BFS；现在等价复用 common.GridWorld._field_from，
        缓存按目标格子命中，reset 时随 _field_cache 一起作废。
        """
        if self.distance_field is not None and self.field_target == self.target:
            return
        self.distance_field = self._field_from(self.target)
        self.field_target = self.target

    def _projected_distances(self):
        """执行 0/1/2 三个动作后，新蛇头到目标的距离（归一化到 0~1）。

        出界按最远（1.0）处理；不可达格子在距离场里是 grid²，归一化后同样封顶 1.0。
        """
        self._ensure_distance_field()
        scale = float(2 * self.grid_size - 2)
        field = self.distance_field
        values = []
        for action in range(ACTION_COUNT):
            direction = self._relative_direction(self.direction, action)
            row, col = self._next_position(self.snake[0], direction)
            if (field is None
                    or not (0 <= row < self.grid_size
                            and 0 <= col < self.grid_size)):
                values.append(1.0)
            else:
                values.append(min(1.0, float(field[row, col]) / scale))
        return values
#%% --- 功能：目标距离场与三个动作的投影距离（结束）---


#%% --- 功能：碰撞、路径与方向 --- [26-12-10; 18:05]
    def _collision(self, position):
        row, col = position
        if not (0 <= row < self.grid_size and 0 <= col < self.grid_size):
            return True
        if position in self.obstacles:
            return True
        # 尾巴会在本步移动，因此直行进入尾格不算碰撞。
        body = set(self.snake[:-1] if self.pending_growth == 0 else self.snake)
        return position in body

    def _danger(self, direction):
        position = self._next_position(self.snake[0], direction)
        return 1.0 if self._collision(position) else 0.0

    def _path_distance(self, start, goal):
        """计算绕过障碍和蛇身的最短路径距离（goal 被占则视为不可达）。"""
        far = self.grid_size * self.grid_size
        if goal is None:
            return far
        if start == goal:
            return 0
        blocked = self.obstacles | set(self.snake[:-1])
        if goal in blocked:
            return far
        return self._grid_distance(start, goal, blocked)

    def action_for_absolute_direction(self, target_direction):
        """把绝对方向转换为相对动作；反向输入返回 None。"""
        return self._action_for_direction(self.direction, target_direction)
#%% --- 功能：碰撞、路径与方向（结束）---


#%% --- 功能：23 维状态 --- [26-12-10; 18:05]
    def state(self):
        """返回结构化 23 维状态。"""
        grid = self.grid_size
        head_row, head_col = self.snake[0]
        target_row, target_col = self.target or self.snake[0]
        direction_one_hot = np.zeros(4, dtype=np.float32)
        direction_one_hot[self.direction] = 1.0
        target_one_hot = np.zeros(len(HEART_NAMES), dtype=np.float32)
        if self.target_type in HEART_NAMES:
            target_one_hot[HEART_NAMES.index(self.target_type)] = 1.0
        left_direction = (self.direction - 1) % 4
        right_direction = (self.direction + 1) % 4
        delta_row = target_row - head_row
        delta_col = target_col - head_col
        path_distance = self._path_distance(
            (head_row, head_col),
            (target_row, target_col),
        )
        target_lifetime = (
            HEART_TYPES[self.target_type]["lifetime"]
            if self.target_type in HEART_TYPES else None
        )
        target_life = (
            float(self.target_remaining) / float(target_lifetime)
            if self.target_remaining is not None and target_lifetime
            else 1.0
        )
        wall_distance = self._wall_distance(
            (head_row, head_col), self.direction)
        features = np.array([
            head_row / (grid - 1),
            head_col / (grid - 1),
            *direction_one_hot,
            delta_row / (grid - 1),
            delta_col / (grid - 1),
            *target_one_hot,
            self._danger(self.direction),
            self._danger(left_direction),
            self._danger(right_direction),
            min(1.0, wall_distance / grid),
            len(self.snake) / (grid * grid),
            self.steps / self.max_steps,
            target_life,
            min(1.0, path_distance / (2 * grid - 2)),
            self.steps_since_score / self.max_no_progress,
        ], dtype=np.float32)

        projected = np.asarray(self._projected_distances(), dtype=np.float32)
        features = np.concatenate([features, projected])

        assert features.shape == (STATE_DIM,)
        return features
#%% --- 功能：23 维状态（结束）---


#%% --- 功能：单步结算 --- [26-12-10; 18:05]
    def step(self, action):
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset()")
        action = int(action)
        self.steps += 1
        self.steps_since_score += 1
        self.direction = self._relative_direction(self.direction, action)
        next_head = self._next_position(self.snake[0], self.direction)

        old_target = self.target
        old_distance = self._path_distance(
            self.snake[0],
            old_target,
        )

        if self._collision(next_head):
            self.done = True
            self.last_event = "collision"
            return StepResult(
                self.state(),
                self.collision_penalty,
                True,
                self.info(),
            )

        self.snake.insert(0, next_head)
        reward = self.step_penalty
        ate_heart = next_head == old_target

        # 回访惩罚：蛇头进入最近“蛇长 + extra”步内走过的格子，判定为绕圈。
        # 尾巴这一步让出的格子默认豁免，否则长蛇“跟着自己身体走”会每步都被误罚。
        previous_visit = self.visit_step.get(next_head)
        revisit_window = len(self.snake) + self.revisit_extra
        tail_cell = self.snake[-1] if self.pending_growth == 0 else None
        tail_exempt = self.revisit_exempt_tail and next_head == tail_cell
        if (previous_visit is not None
                and self.steps - previous_visit <= revisit_window
                and not tail_exempt):
            self.revisits += 1
            reward -= self.revisit_penalty
        self.visit_step[next_head] = self.steps

        if ate_heart:
            config = HEART_TYPES[self.target_type]
            self.score += int(config["score"])
            if int(config["score"]) > 0:
                self.steps_since_score = 0
            reward += float(config["reward"])
            self.pending_growth += max(0, int(config["grow"]) - 1)
            if config["shrink"]:
                remove_count = min(
                    int(config["shrink"]) + 1,
                    max(0, len(self.snake) - 1),
                )
                if remove_count:
                    del self.snake[-remove_count:]
                if len(self.snake) < 3:
                    self.done = True
                    reward += self.collision_penalty
            self.last_event = self.target_type
            self.path_event = self.target_type
            self._spawn_target()
        else:
            self.last_event = "move"
            if self.target_remaining is not None:
                self.target_remaining -= 1
                if self.target_remaining <= 0:
                    self.last_event = "expired"
                    self._spawn_target()

        if not ate_heart:
            if self.pending_growth > 0:
                self.pending_growth -= 1
            else:
                self.snake.pop()

        if (
            self.reward_shaping
            and not ate_heart
            and old_target is not None
            and self.target == old_target
        ):
            new_distance = self._path_distance(
                self.snake[0],
                self.target,
            )
            reward += float(np.clip(
                0.03 * (old_distance - new_distance), -0.03, 0.03))

        # 硬截止：当前目标从生成到现在用掉的步数超过 deadline 就终止，额外 −0.5。
        elapsed = self.steps - self.target_step_start
        if not self.done and elapsed > self.target_deadline:
            self.done = True
            reward -= 0.5
            self.last_event = "deadline"

        if (
            not self.done
            and self.steps_since_score >= self.max_no_progress
        ):
            self.done = True
            reward -= 0.5
            self.last_event = "no_progress"

        if not self.done and self.steps >= self.max_steps:
            self.done = True
            reward -= 0.2
            self.last_event = "timeout"

        return StepResult(self.state(), float(reward), self.done, self.info())
#%% --- 功能：单步结算（结束）---


#%% --- 功能：info 统计 --- [26-12-10; 18:05]
    def info(self):
        return {
            "score": int(self.score),
            "steps": int(self.steps),
            "length": int(len(self.snake)),
            "target_type": self.target_type,
            "event": self.last_event,
            "steps_since_score": int(self.steps_since_score),
            "deadline": int(self.target_deadline),
            "overdue": int(max(
                0, self.steps - self.target_step_start - self.target_deadline)),
            "elapsed": int(self.steps - self.target_step_start),
            "revisits": int(self.revisits),
            "revisit_window": int(len(self.snake) + self.revisit_extra),
        }
#%% --- 功能：info 统计（结束）---


#%% --- 功能：启发式基线 --- [26-12-10; 18:05]
def heuristic_action(env):
    """基于安全性和目标接近度的简单启发式策略。"""
    head = env.snake[0]
    target = env.target
    candidates = [env.direction, (env.direction - 1) % 4,
                  (env.direction + 1) % 4]
    action_by_direction = {
        env.direction: 0,
        (env.direction - 1) % 4: 1,
        (env.direction + 1) % 4: 2,
    }
    best_action, best_score = 0, float("-inf")
    for direction in candidates:
        next_pos = env._next_position(head, direction)
        if env._collision(next_pos):
            continue
        if target is None:
            distance = 0
        else:
            distance = abs(target[0] - next_pos[0]) + abs(
                target[1] - next_pos[1])
        dr, dc = DIRECTIONS[direction]
        edge_penalty = 0.0
        if not (0 <= next_pos[0] + dr < env.grid_size
                and 0 <= next_pos[1] + dc < env.grid_size):
            edge_penalty = 2.0
        score = -distance - edge_penalty
        if score > best_score:
            best_score = score
            best_action = action_by_direction[direction]
    return best_action
#%% --- 功能：启发式基线（结束）---


#%% --- 功能：DQN / PPO 共用的环境配置 --- [26-12-10; 18:05]
# 每一项都等于旧 SnakeEnv 的默认值，也就是 23 维状态训练所用的环境。
ENV_CONFIG = {
    "grid_size": GRID_SIZE,
    "obstacle_count": OBSTACLE_COUNT,
    "max_steps": MAX_STEPS,
    "reward_shaping": True,
    "step_penalty": -0.01,
    "collision_penalty": -2.0,
    "max_no_progress": 180,
    "deadline_factor": DEFAULT_DEADLINE_FACTOR,
    "deadline_margin": DEFAULT_DEADLINE_MARGIN,
    "revisit_extra": DEFAULT_REVISIT_EXTRA,
    "revisit_exempt_tail": DEFAULT_REVISIT_EXEMPT_TAIL,
    "revisit_penalty": DEFAULT_REVISIT_PENALTY,
}


def make_env(seed=0, **overrides):
    """按统一配置创建环境；overrides 只用于临时实验，传错参数名立即报错。"""
    unknown = set(overrides) - set(ENV_CONFIG)
    if unknown:
        raise TypeError(f"未知的环境参数：{sorted(unknown)}")
    config = dict(ENV_CONFIG)
    config.update(overrides)
    return SnakeEnv(seed=seed, **config)
#%% --- 功能：DQN / PPO 共用的环境配置（结束）---

# [26-12-11; 13:51] 新建：双蛇四算法 round-robin 评估（多 seed、胜率矩阵、死因/长度、曲线）。
"""双蛇 round-robin 评估：DQN-Base / DQN-OM / PPO-Base / PPO-OM（可选 heuristic）。

只加载 checkpoint，不训练：

    python snake_final/dual_snakes/evaluate.py `
        --games 100 --eval-seeds 4321,4322,4323

每对算法跑 `--games` 局，A/B 两个座位各一半，并对同一张地图各打一局，
避免先手偏差。所有算法两两对战，生成胜率矩阵。

输出：
    eval_details.csv        逐局明细
    eval_summary.json       汇总（模型统计、胜率矩阵、配对统计、多 seed 稳定性）
    eval_summary.md         报告用表格
    round_robin_heatmap.png
    death_causes.png
    length_win_rate.png
    seed_stability.png
    <algo>_training.png / <algo>_loss.png / <algo>_eval.png

说明：单蛇的 evaluate.py 只做单蛇；本文件负责双蛇的四算法对战图。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

#%% --- 功能：导入与常量 --- [26-12-11; 13:51]
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from common import ACTION_COUNT, winner_of  # noqa: E402
from env import DuelEnv, add_reward_args, reward_config_from_args  # noqa: E402

MODEL_ALGOS = ("dqn_base", "dqn_om", "ppo_base", "ppo_om")
LENGTH_BUCKETS = ((3, 5), (6, 9), (10, 14), (15, 19), (20, 10 ** 9))
BUCKET_LABELS = ("3-5", "6-9", "10-14", "15-19", "20+")
# [26-12-11; 13:51] 死因映射到报告需要的四类 + other。
CAUSE_GROUPS = {
    "self": {"self"},
    "wall": {"wall", "obstacle"},
    "body_hit": {"body_hit"},
    "head_on": {"head_on"},
}
CAUSE_OTHER = {"mutual_body_hit", "deadline", "no_progress", "timeout",
               "alive", "unknown"}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
       6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
#%% --- 功能：导入与常量（结束）---


#%% --- 功能：策略封装 --- [26-12-11; 13:51]
class HeuristicPolicy:
    """启发式策略：A/B 都走环境内的启发式动作。"""

    def act_agent(self, env, agent_index):
        return env.heuristic_action(int(agent_index))


class RandomPolicy:
    """随机基线；每个 eval seed 独立 RNG。"""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act_agent(self, env, agent_index):
        return int(self.rng.integers(0, ACTION_COUNT))


def resolve_model_path(algo, results_dir):
    # [26-12-11; 13:55] 跟随 --results-dir，而不是 gui 的固定 results 目录。
    base = Path(results_dir)
    candidates = [
        base / f"{algo}.pt",
        base / f"{algo}_latest.pt",
        base / f"{algo}_best.pt",
    ]
    existing = [path for path in candidates if path.is_file()]
    if existing:
        return max(existing, key=lambda path: path.stat().st_mtime)
    return candidates[0]


def build_factories(policies, device, results_dir):
    """返回 {name: factory(seed)}；模型只加载一次，random 每个 seed 新建。"""
    factories = {}
    for name in policies:
        if name == "heuristic":
            policy = HeuristicPolicy()
            factories[name] = lambda _seed, policy=policy: policy
        elif name == "random":
            factories[name] = lambda seed: RandomPolicy(seed)
        elif name in MODEL_ALGOS:
            from gui import DQNPolicy, PPOPolicy
            path = resolve_model_path(name, results_dir)
            if not Path(path).is_file():
                print(f"[skip] {name} checkpoint 不存在：{path}")
                continue
            if name in ("dqn_base", "dqn_om"):
                policy = DQNPolicy(name, path, device)
            else:
                policy = PPOPolicy(name, path, device)
            print(f"[{name}] {path}")
            factories[name] = lambda _seed, policy=policy: policy
        else:
            raise SystemExit(f"未知策略：{name}")
    return factories
#%% --- 功能：策略封装（结束）---


#%% --- 功能：对局与多 seed --- [26-12-11; 13:51]
def run_game(env, policy_0, policy_1, model_0, model_1,
             seed, pair, game, map_seed, orientation):
    env.reset(seed=map_seed)
    done = False
    info = env.info()
    # [26-12-11; 13:53] 死亡时 env 会清空 body，记录死前长度用于长度统计。
    last_lengths = [len(env.snakes[0].body), len(env.snakes[1].body)]
    while not done:
        last_lengths = [len(env.snakes[0].body), len(env.snakes[1].body)]
        action_0 = policy_0.act_agent(env, 0)
        action_1 = policy_1.act_agent(env, 1)
        result = env.step((action_0, action_1))
        done = result.done
        info = result.info
    agents = info["agents"]
    score_0, score_1 = int(agents[0]["score"]), int(agents[1]["score"])
    alive_0, alive_1 = bool(agents[0]["alive"]), bool(agents[1]["alive"])
    length_0 = (int(agents[0]["length"]) if alive_0
                else int(last_lengths[0]))
    length_1 = (int(agents[1]["length"]) if alive_1
                else int(last_lengths[1]))
    seat_winner = winner_of(score_0, score_1, alive_0, alive_1)
    if seat_winner == "draw":
        winner_model = "draw"
    elif seat_winner == "A":
        winner_model = model_0
    else:
        winner_model = model_1
    return {
        "seed": seed,
        "pair": pair,
        "game": game,
        "orientation": orientation,
        "map_seed": map_seed,
        "model_0": model_0,
        "model_1": model_1,
        "score_0": score_0,
        "score_1": score_1,
        "length_0": length_0,
        "length_1": length_1,
        "alive_0": alive_0,
        "alive_1": alive_1,
        "cause_0": agents[0].get("cause") or "",
        "cause_1": agents[1].get("cause") or "",
        "kills_0": int(agents[0].get("kills", 0)),
        "kills_1": int(agents[1].get("kills", 0)),
        "winner_seat": seat_winner,
        "winner_model": winner_model,
        "steps": int(info["steps"]),
    }


def run_pair(args, env, policies, model_0, model_1,
             seed, pair_index, pair_name, log_every=0):
    rows = []
    half = int(args.games) // 2
    for game in range(1, half + 1):
        map_seed = seed * 100000 + pair_index * 1000 + game
        rows.append(run_game(
            env, policies[model_0], policies[model_1],
            model_0, model_1, seed, pair_name, game,
            map_seed, "a_first"))
        rows.append(run_game(
            env, policies[model_1], policies[model_0],
            model_1, model_0, seed, pair_name, game,
            map_seed, "b_first"))
        if log_every and game % log_every == 0:
            print(f"[{pair_name} seed={seed}] {game}/{half} maps",
                  flush=True)
    if int(args.games) % 2:
        game = half + 1
        map_seed = seed * 100000 + pair_index * 1000 + game
        rows.append(run_game(
            env, policies[model_0], policies[model_1],
            model_0, model_1, seed, pair_name, game,
            map_seed, "a_first"))
    return rows
#%% --- 功能：对局与多 seed（结束）---


#%% --- 功能：统计 --- [26-12-11; 13:51]
def wilson_interval(wins, games, z=1.96):
    if games <= 0:
        return 0.0, 0.0
    p = wins / games
    denominator = 1.0 + z * z / games
    center = (p + z * z / (2 * games)) / denominator
    margin = (z * ((p * (1 - p) / games
                    + z * z / (4 * games * games)) ** 0.5)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def mean_ci95(values, use_t=False):
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    if count == 0:
        return 0.0, 0.0
    mean = float(np.mean(values))
    if count < 2:
        return mean, 0.0
    std = float(np.std(values, ddof=1))
    critical = T95.get(count - 1, 1.96) if use_t else 1.96
    return mean, critical * std / math.sqrt(count)


def length_bucket_stats(rows, model):
    result = []
    for (low, high), label in zip(LENGTH_BUCKETS, BUCKET_LABELS):
        subset = []
        for row in rows:
            if row["model_0"] == model:
                length, win = row["length_0"], row["winner_model"] == model
            elif row["model_1"] == model:
                length, win = row["length_1"], row["winner_model"] == model
            else:
                continue
            if low <= length <= high:
                subset.append(win)
        if subset:
            result.append({
                "bucket": label,
                "games": len(subset),
                "win_rate": float(np.mean(subset)),
            })
    return result


def model_stats(rows, model):
    games = wins = losses = draws = deaths = 0
    scores, lengths, steps, kills = [], [], [], []
    causes = Counter()
    length_wins = []
    for row in rows:
        if row["model_0"] == model:
            seat = 0
        elif row["model_1"] == model:
            seat = 1
        else:
            continue
        games += 1
        scores.append(row[f"score_{seat}"])
        lengths.append(row[f"length_{seat}"])
        steps.append(row["steps"])
        kills.append(row[f"kills_{seat}"])
        length_wins.append(1.0 if row["winner_model"] == model else 0.0)
        if row["winner_model"] == "draw":
            draws += 1
        elif row["winner_model"] == model:
            wins += 1
        else:
            losses += 1
        # [26-12-11; 13:56] 死因只统计真正出局的局，存活局不进入分母。
        if not row[f"alive_{seat}"]:
            deaths += 1
            cause = row[f"cause_{seat}"] or "unknown"
            causes[cause] += 1
    low, high = wilson_interval(wins, games)
    cause_groups = Counter()
    for cause, count in causes.items():
        # [26-12-11; 13:55] 显式使用 CAUSE_OTHER，避免未归类死因漏计。
        if cause in CAUSE_OTHER:
            group = "other"
        else:
            group = next((name for name, values in CAUSE_GROUPS.items()
                          if cause in values), "other")
        cause_groups[group] += count
    length_corr = 0.0
    if games > 1:
        with np.errstate(invalid="ignore"):
            length_corr = float(np.corrcoef(lengths, length_wins)[0, 1])
        if not np.isfinite(length_corr):
            length_corr = 0.0
    steps_corr = 0.0
    if games > 1:
        with np.errstate(invalid="ignore"):
            steps_corr = float(np.corrcoef(lengths, steps)[0, 1])
        if not np.isfinite(steps_corr):
            steps_corr = 0.0
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / games if games else 0.0,
        "win_rate_ci95": [low, high],
        "decisive_rate": wins / max(1, wins + losses),
        "deaths": deaths,
        "mean_score": float(np.mean(scores)) if scores else 0.0,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "mean_kills": float(np.mean(kills)) if kills else 0.0,
        "death_causes": dict(cause_groups),
        "length_buckets": length_bucket_stats(rows, model),
        "length_win_corr": length_corr,
        "length_steps_corr": steps_corr,
    }


def build_matrix(rows, names):
    directed = {(a, b): {"games": 0, "wins": 0, "draws": 0}
                for a in names for b in names if a != b}
    for row in rows:
        a, b = row["model_0"], row["model_1"]
        if (a, b) not in directed:
            continue
        directed[(a, b)]["games"] += 1
        directed[(b, a)]["games"] += 1
        if row["winner_model"] == "draw":
            directed[(a, b)]["draws"] += 1
            directed[(b, a)]["draws"] += 1
        elif row["winner_model"] == a:
            directed[(a, b)]["wins"] += 1
        else:
            directed[(b, a)]["wins"] += 1
    matrix = {}
    for (a, b), item in directed.items():
        matrix.setdefault(a, {})[b] = {
            **item,
            "win_rate": (
                item["wins"] / item["games"] if item["games"] else 0.0),
            "draw_rate": (
                item["draws"] / item["games"] if item["games"] else 0.0),
        }
    return matrix


def pair_stats(rows, names):
    result = []
    for a, b in combinations(names, 2):
        subset = [row for row in rows
                  if {row["model_0"], row["model_1"]} == {a, b}]
        stats_a = model_stats(subset, a)
        stats_b = model_stats(subset, b)
        result.append({
            "a": a,
            "b": b,
            "games": len(subset),
            "wins_a": stats_a["wins"],
            "wins_b": stats_b["wins"],
            "draws": stats_a["draws"],
            "win_rate_a": stats_a["win_rate"],
            "win_rate_b": stats_b["win_rate"],
            # [26-12-11; 13:56] 两两对局也带 Wilson 区间，报告可直接引用。
            "win_rate_a_ci95": stats_a["win_rate_ci95"],
            "win_rate_b_ci95": stats_b["win_rate_ci95"],
        })
    return result


def aggregate(values):
    mean, half = mean_ci95(values, use_t=True)
    return {
        "values": [float(value) for value in values],
        "mean": mean,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "ci95": [mean - half, mean + half],
    }
#%% --- 功能：统计（结束）---


#%% --- 功能：输出 CSV / JSON / Markdown --- [26-12-11; 13:51]
DETAIL_FIELDS = (
    "seed", "pair", "game", "orientation", "map_seed", "model_0", "model_1",
    "score_0", "score_1", "length_0", "length_1", "alive_0", "alive_1",
    "cause_0", "cause_1", "kills_0", "kills_1", "winner_seat",
    "winner_model", "steps",
)


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=DETAIL_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(summary, path):
    lines = ["# 双蛇 round-robin 评估", "",
             f"- eval seeds: {summary['eval_seeds']}",
             f"- games per pair: {summary['games_per_pair']}",
             f"- policies: {', '.join(summary['policies'])}",
             f"- eval seconds: {summary['timing']['eval_seconds']:.2f}",
             ""]
    lines += ["| model | games | wins | losses | draws | win rate | "
              "95% CI | mean score | mean length |",
              "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for name, item in summary["models"].items():
        low, high = item["win_rate_ci95"]
        lines.append(
            f"| {name} | {item['games']} | {item['wins']} | "
            f"{item['losses']} | {item['draws']} | "
            f"{item['win_rate']:.1%} | [{low:.1%}, {high:.1%}] | "
            f"{item['mean_score']:.1f} | {item['mean_length']:.2f} |")
    lines += ["", "## 胜率矩阵（行 vs 列，A/B 换座后）", ""]
    names = summary["policies"]
    lines.append("| A \\ B | " + " | ".join(names) + " |")
    lines.append("|---|" + "---:|" * len(names))
    for a in names:
        cells = []
        for b in names:
            if a == b:
                cells.append("—")
            else:
                item = summary["matrix"][a][b]
                cells.append(f"{item['win_rate']:.1%} (n={item['games']})")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += ["", "## 两两对局", "",
              "| A | B | games | A wins | B wins | draws | A win rate | "
              "A 95% CI | B win rate | B 95% CI |",
              "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
    for item in summary["pairs"]:
        low_a, high_a = item["win_rate_a_ci95"]
        low_b, high_b = item["win_rate_b_ci95"]
        lines.append(
            f"| {item['a']} | {item['b']} | {item['games']} | "
            f"{item['wins_a']} | {item['wins_b']} | {item['draws']} | "
            f"{item['win_rate_a']:.1%} | [{low_a:.1%}, {high_a:.1%}] | "
            f"{item['win_rate_b']:.1%} | [{low_b:.1%}, {high_b:.1%}] |")
    lines += ["", "## 多 seed 稳定性（每个 seed 的胜率）", ""]
    seeds = summary["eval_seeds"]
    lines.append("| model | " + " | ".join(str(seed) for seed in seeds)
                 + " | mean ± std | 95% CI |")
    lines.append("|---|" + "---:|" * len(seeds) + "---|---|")
    for name, item in summary["models"].items():
        stable = item["seed_stability"]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{value:.1%}" for value in stable["win_rate"]["values"])
            + f" | {stable['win_rate']['mean']:.1%} ± "
              f"{stable['win_rate']['std']:.1%} | "
              f"[{stable['win_rate']['ci95'][0]:.1%}, "
              f"{stable['win_rate']['ci95'][1]:.1%}] |")
    lines += ["", "## 长度与胜率", ""]
    for name, item in summary["models"].items():
        lines.append(f"- {name}: length ↔ win 相关 {item['length_win_corr']:.3f}; "
                     f"length ↔ steps 相关 {item['length_steps_corr']:.3f}")
    if summary["training_records"]:
        lines += ["", "## 训练记录", ""]
        for algo, record in summary["training_records"].items():
            lines.append(f"- {algo}: {record}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
#%% --- 功能：输出 CSV / JSON / Markdown（结束）---


#%% --- 功能：可选绘图 --- [26-12-11; 13:51]
def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plots] matplotlib 不可用，跳过绘图")
        return None
    return plt


def plot_heatmap(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    names = summary["policies"]
    data = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            data[i, j] = (np.nan if a == b
                          else summary["matrix"][a][b]["win_rate"])
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(data, cmap="RdYlGn", vmin=0, vmax=1)
    axis.set_xticks(range(len(names)))
    axis.set_yticks(range(len(names)))
    axis.set_xticklabels(names, rotation=25, ha="right")
    axis.set_yticklabels(names)
    axis.set_title("Dual snakes: round-robin win rate (row vs column)")
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                axis.text(j, i, f"{data[i, j]:.0%}", ha="center",
                          va="center", fontsize=8)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(output_dir) / "round_robin_heatmap.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_death_causes(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    names = summary["policies"]
    categories = ["self", "wall", "body_hit", "head_on", "other"]
    colors = {"self": "#D7263D", "wall": "#F28C28",
              "body_hit": "#6C8FD6", "head_on": "#2F6B5A",
              "other": "#BFC6C8"}
    data = {category: [] for category in categories}
    for name in names:
        item = summary["models"][name]
        total = max(1, item["deaths"])
        for category in categories:
            data[category].append(
                item["death_causes"].get(category, 0) / total)
    fig, axis = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(names))
    for category in categories:
        values = np.asarray(data[category])
        axis.bar(names, values, bottom=bottom, label=category,
                 color=colors[category])
        bottom += values
    axis.set_ylabel("fraction of games")
    axis.set_title("Dual snakes: death causes")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(output_dir) / "death_causes.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_length_win_rate(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    fig, axis = plt.subplots(figsize=(7, 4))
    for name, item in summary["models"].items():
        buckets = item["length_buckets"]
        if buckets:
            axis.plot([bucket["bucket"] for bucket in buckets],
                      [bucket["win_rate"] for bucket in buckets],
                      marker="o", label=name)
    axis.set_xlabel("final length bucket")
    axis.set_ylabel("win rate")
    axis.set_title("Dual snakes: final length vs win rate")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = Path(output_dir) / "length_win_rate.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_seed_stability(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    fig, axis = plt.subplots(figsize=(7, 4))
    for name, item in summary["models"].items():
        values = item["seed_stability"]["win_rate"]["values"]
        axis.plot(values, marker="o", label=name)
    axis.set_xlabel("eval seed index")
    axis.set_ylabel("win rate")
    axis.set_title("Dual snakes: seed stability")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = Path(output_dir) / "seed_stability.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def _read_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _rolling(values, window):
    if not values:
        return []
    window = max(1, min(window, len(values)))
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel,
                       mode="valid").tolist()


def plot_training_curves(results_dir, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    for algo in MODEL_ALGOS:
        rows = _read_csv(Path(results_dir) / f"{algo}_log.csv")
        if not rows:
            continue
        scores = [
            float(row.get("mean_total", 0))
            if row.get("mean_total") not in (None, "")
            else (float(row.get("score_A", 0))
                  + float(row.get("score_B", 0))) / 2
            for row in rows]
        winners = [row.get("winner", "") for row in rows]
        win_a = [1.0 if value == "A" else 0.0 for value in winners]
        win_b = [1.0 if value == "B" else 0.0 for value in winners]
        window = min(50, max(1, len(rows) // 10))
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        axes[0].plot(_rolling(scores, window), color="#2F6B5A")
        axes[0].set_ylabel("mean score")
        axes[0].set_title(f"{algo}: training score")
        axes[1].plot(_rolling(win_a, window), label="A win rate")
        axes[1].plot(_rolling(win_b, window), label="B win rate")
        axes[1].set_ylabel("win rate")
        axes[1].set_xlabel("episode / update")
        axes[1].legend(frameon=False, fontsize=8)
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        path = Path(output_dir) / f"{algo}_training.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"[plot] {path}")

        loss = [row.get("mean_loss", row.get("loss", "")) for row in rows]
        loss = [(index, float(value)) for index, value in enumerate(loss)
                if value not in (None, "", "nan")]
        if loss:
            fig, axis = plt.subplots(figsize=(7, 4))
            axis.plot([item[0] for item in loss],
                      [item[1] for item in loss], color="#D7263D")
            axis.set_xlabel("log row")
            axis.set_ylabel("loss")
            axis.set_title(f"{algo}: training loss")
            axis.grid(alpha=0.25)
            fig.tight_layout()
            path = Path(output_dir) / f"{algo}_loss.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"[plot] {path}")

        eval_rows = _read_csv(Path(results_dir) / f"{algo}_eval.csv")
        if eval_rows:
            x = [float(row.get("update", row.get("episode", 0)))
                 for row in eval_rows]
            fig, axis = plt.subplots(figsize=(7, 4))
            for key, label in (("win_A", "A win"), ("win_B", "B win"),
                               ("draw", "draw")):
                values = [float(row[key]) for row in eval_rows
                          if row.get(key) not in (None, "")]
                if values:
                    axis.plot(x[:len(values)], values, marker="o", label=label)
            axis.set_xlabel("update / episode")
            axis.set_ylabel("rate")
            axis.set_title(f"{algo}: evaluation")
            axis.grid(alpha=0.25)
            axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            path = Path(output_dir) / f"{algo}_eval.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"[plot] {path}")
#%% --- 功能：可选绘图（结束）---


#%% --- 功能：命令行与主流程 --- [26-12-11; 13:51]
def read_training_records(results_dir):
    records = {}
    for algo in MODEL_ALGOS:
        path = Path(results_dir) / f"{algo}_meta.json"
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        keep = {}
        for key in ("algorithm", "episodes", "updates", "total_steps",
                    "total_timesteps", "seconds", "seed", "model", "log"):
            if key in payload:
                keep[key] = payload[key]
        records[algo] = keep
    return records


def build_parser():
    parser = argparse.ArgumentParser(description="双蛇 round-robin 评估（不训练）")
    parser.add_argument("--games", type=int, default=100,
                        help="每对算法的总局数；A/B 各一半")
    parser.add_argument("--eval-seeds", default="4321,4322,4323")
    parser.add_argument("--policies",
                        default="dqn_base,dqn_om,ppo_base,ppo_om",
                        help="逗号分隔；可加 heuristic / random")
    # [26-12-11; 13:53] 合并成一个 --no-heuristic 开关，默认加入 heuristic。
    parser.add_argument("--no-heuristic", dest="include_heuristic",
                        action="store_false", default=True,
                        help="不加入 heuristic 基准（默认加入）")
    parser.add_argument("--results-dir", default=str(_PACKAGE_DIR / "results"))
    parser.add_argument("--output-dir",
                        default=str(_PACKAGE_DIR / "results" / "eval_report"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--obstacles", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--no-plots", action="store_true")
    add_reward_args(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    seeds = [int(value) for value in args.eval_seeds.split(",")
             if value.strip()]
    policies = [name.strip() for name in args.policies.split(",")
                if name.strip()]
    # [26-12-11; 13:55] --no-heuristic 同时过滤显式列出的 heuristic。
    if not args.include_heuristic:
        policies = [name for name in policies if name != "heuristic"]
    if args.include_heuristic and "heuristic" not in policies:
        policies.append("heuristic")
    if len(policies) < 2 or not seeds or args.games < 2:
        raise SystemExit("至少两个策略、一个 seed、--games >= 2")

    from common import resolve_device
    device = (resolve_device(args.device)
              if any(name in MODEL_ALGOS for name in policies) else None)
    load_start = time.perf_counter()
    factories = build_factories(policies, device, args.results_dir)
    load_seconds = time.perf_counter() - load_start
    policies = [name for name in policies if name in factories]
    if len(policies) < 2:
        raise SystemExit("可用策略少于两个：检查 checkpoint")

    rows = []
    eval_start = time.perf_counter()
    pairs = list(combinations(policies, 2))
    for seed in seeds:
        seed_policies = {name: factory(seed)
                         for name, factory in factories.items()}
        for pair_index, (a, b) in enumerate(pairs):
            env = DuelEnv(
                grid_size=args.grid_size,
                obstacle_count=args.obstacles,
                max_steps=args.max_steps,
                seed=seed,
                reward_config=reward_config_from_args(args),
                single_death_ends_round=True,
            )
            rows.extend(run_pair(
                args, env, seed_policies, a, b,
                seed, pair_index, f"{a} vs {b}", args.log_every))
    eval_seconds = time.perf_counter() - eval_start

    models = {}
    for name in policies:
        item = model_stats(rows, name)
        per_seed = {}
        for seed in seeds:
            seed_rows = [row for row in rows if row["seed"] == seed]
            seed_stats = model_stats(seed_rows, name)
            per_seed[seed] = {
                "win_rate": seed_stats["win_rate"],
                "mean_score": seed_stats["mean_score"],
            }
        item["seed_stability"] = {
            "win_rate": aggregate(
                [per_seed[seed]["win_rate"] for seed in seeds]),
            "mean_score": aggregate(
                [per_seed[seed]["mean_score"] for seed in seeds]),
        }
        models[name] = item

    summary = {
        "eval_seeds": seeds,
        "games_per_pair": args.games,
        "policies": policies,
        "models": models,
        "matrix": build_matrix(rows, policies),
        "pairs": pair_stats(rows, policies),
        "timing": {
            "load_seconds": load_seconds,
            "eval_seconds": eval_seconds,
            "games_per_second": len(rows) / eval_seconds if eval_seconds else 0.0,
        },
        "training_records": read_training_records(args.results_dir),
        "ranking": sorted(
            ({"model": name, **item} for name, item in models.items()),
            key=lambda item: item["win_rate"], reverse=True),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "eval_details.csv"
    json_path = output_dir / "eval_summary.json"
    md_path = output_dir / "eval_summary.md"
    write_csv(rows, csv_path)
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    write_markdown(summary, md_path)
    if not args.no_plots:
        plot_heatmap(summary, output_dir)
        plot_death_causes(summary, output_dir)
        plot_length_win_rate(summary, output_dir)
        plot_seed_stability(summary, output_dir)
        plot_training_curves(args.results_dir, output_dir)

    print(f"games={len(rows)} eval={eval_seconds:.2f}s")
    for item in summary["ranking"]:
        low, high = item["win_rate_ci95"]
        print(f"{item['model']}: {item['win_rate']:.1%} "
              f"[{low:.1%}, {high:.1%}]  score={item['mean_score']:.1f}")
    print(f"details: {csv_path}")
    print(f"summary: {json_path}")
    print(f"markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行与主流程（结束）---

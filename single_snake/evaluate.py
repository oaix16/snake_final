# [26-12-11; 11:59] 新建：单蛇统一评估（多 seed、基准对比、死因/长度、计时、绘图）。
"""单蛇评估：DQN / PPO 与 random / heuristic 的对比。

不训练、不改模型，只加载现有 checkpoint：

    python snake_final/single_snake/evaluate.py `
        --episodes 100 --eval-seeds 4321,4322,4323

    # 指定模型与输出目录
    python snake_final/single_snake/evaluate.py `
        --dqn-model snake_final/single_snake/results/dqn_snake.pt `
        --ppo-model snake_final/single_snake/results/ppo_snake.pt `
        --episodes 100 --eval-seeds 4321,4322,4323 `
        --output-dir snake_final/single_snake/results/eval_report

输出：
    eval_details.csv   逐局明细（seed / policy / score / steps / length / event / ...）
    eval_summary.json  汇总（均值、CI、死因、长度分桶、多 seed 稳定性、对比）
    eval_summary.md    可直接放进报告的表格
    *.png              可选图：策略对比、死因、长度分桶、seed 稳定性、训练曲线

说明：单蛇没有对手，因此 round-robin 胜率热力图、四算法对战这类图属于双蛇
（见 dual_snakes/），本文件只生成单蛇可解释的统计图。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

#%% --- 功能：导入与常量 --- [26-12-11; 11:59]
_PACKAGE_DIR = Path(__file__).resolve().parent
_FINAL_DIR = _PACKAGE_DIR.parent
for _path in (str(_FINAL_DIR), str(_PACKAGE_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from common import ACTION_COUNT, summarize_single_rows  # noqa: E402
from env import heuristic_action, make_env  # noqa: E402

LENGTH_BUCKETS = ((3, 5), (6, 9), (10, 14), (15, 19), (20, 10 ** 9))
BUCKET_LABELS = ("3-5", "6-9", "10-14", "15-19", "20+")
TERMINAL_EVENTS = ("collision", "deadline", "no_progress", "timeout")
# [26-12-11; 13:29] 小样本 95% t 临界值（df=1..10）。
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
       6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
#%% --- 功能：导入与常量（结束）---


#%% --- 功能：跑局与逐局记录 --- [26-12-11; 11:59]
def run_episodes(env, episodes, policy, policy_name="", seed=None):
    """用 policy(state, env) 跑若干局，返回带诊断字段的逐局记录。"""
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
            "seed": seed,
            "policy": policy_name,
            "episode": episode,
            "score": int(info["score"]),
            "steps": int(info["steps"]),
            "length": int(info["length"]),
            "return": float(total_reward),
            "event": str(info.get("event", "")),
            "target_type": str(info.get("target_type", "")),
            "deadline": int(info.get("deadline", 0)),
            "overdue": int(info.get("overdue", 0)),
            "revisits": int(info.get("revisits", 0)),
            "steps_since_score": int(info.get("steps_since_score", 0)),
        })
    return rows
#%% --- 功能：跑局与逐局记录（结束）---


#%% --- 功能：统计与置信区间 --- [26-12-11; 11:59]
def mean_ci95(values, use_t=False):
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    if count == 0:
        return 0.0, 0.0
    mean = float(np.mean(values))
    if count < 2:
        return mean, 0.0
    std = float(np.std(values, ddof=1))
    # [26-12-11; 13:29] seed 数很少时用 t 临界值；逐局（n 大）仍用 1.96。
    critical = 1.96
    if use_t:
        critical = T95.get(count - 1, 1.96)
    half = critical * std / math.sqrt(count)
    return mean, half


def length_bucket_rows(rows):
    result = []
    for (low, high), label in zip(LENGTH_BUCKETS, BUCKET_LABELS):
        subset = [row for row in rows if low <= row["length"] <= high]
        if not subset:
            continue
        result.append({
            "bucket": label,
            "games": len(subset),
            "mean_steps": float(np.mean([row["steps"] for row in subset])),
            "mean_score": float(np.mean([row["score"] for row in subset])),
        })
    return result


def summarize(rows):
    """在 common.summarize_single_rows 的基础上补充诊断统计。"""
    base = summarize_single_rows(rows)
    count = len(rows)
    scores = [row["score"] for row in rows]
    lengths = [row["length"] for row in rows]
    steps = [row["steps"] for row in rows]
    returns = [row["return"] for row in rows]
    mean, half = mean_ci95(scores)
    _, steps_half = mean_ci95(steps)
    causes = Counter(row["event"] for row in rows)
    rates = {
        f"{event}_rate": (causes.get(event, 0) / count if count else 0.0)
        for event in TERMINAL_EVENTS
    }
    other = count - sum(causes.get(event, 0) for event in TERMINAL_EVENTS)
    rates["other_rate"] = other / count if count else 0.0
    correlation = 0.0
    if count > 1:
        with np.errstate(invalid="ignore"):
            correlation = float(np.corrcoef(lengths, steps)[0, 1])
        if not np.isfinite(correlation):
            correlation = 0.0
    base.update({
        "mean_score": mean,
        "ci95_score": [mean - half, mean + half],
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "ci95_steps": [float(np.mean(steps)) - steps_half,
                       float(np.mean(steps)) + steps_half],
        "median_score": float(np.median(scores)) if scores else 0.0,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_revisits": (
            float(np.mean([row["revisits"] for row in rows]))
            if rows else 0.0),
        "length_steps_corr": correlation,
        "death_causes": dict(causes),
        "rates": rates,
        "length_buckets": length_bucket_rows(rows),
    })
    return base
#%% --- 功能：统计与置信区间（结束）---


#%% --- 功能：多 seed 聚合与对比 --- [26-12-11; 11:59]
def aggregate_seed_stats(per_seed):
    """per_seed: {seed: summary} -> 均值/标准差/CI across seeds。"""
    seeds = sorted(per_seed)
    if not seeds:
        return {}
    result = {"seeds": seeds, "per_seed": per_seed}
    for key in ("mean_score", "mean_length", "mean_steps", "mean_return"):
        values = [per_seed[seed][key] for seed in seeds]
        # [26-12-11; 13:29] seed 间比较用 t 区间，避免 3 个 seed 时低估误差。
        mean, half = mean_ci95(values, use_t=True)
        result[key] = {
            "values": values,
            "mean": mean,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "ci95": [mean - half, mean + half],
        }
    return result


def compare_policies(per_policy_seed_scores):
    """按同 seed 的均值配对比较两个策略的分数差。"""
    names = list(per_policy_seed_scores)
    comparisons = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            seeds = sorted(set(per_policy_seed_scores[name_a])
                           & set(per_policy_seed_scores[name_b]))
            if not seeds:
                continue
            diffs = [per_policy_seed_scores[name_a][seed]
                     - per_policy_seed_scores[name_b][seed]
                     for seed in seeds]
            mean, half = mean_ci95(diffs, use_t=True)
            if mean - half > 0:
                winner = name_a
            elif mean + half < 0:
                winner = name_b
            else:
                winner = "no significant difference"
            comparisons.append({
                "policy_a": name_a,
                "policy_b": name_b,
                "mean_diff": mean,
                "ci95_diff": [mean - half, mean + half],
                "winner": winner,
                "seeds": seeds,
            })
    return comparisons
#%% --- 功能：多 seed 聚合与对比（结束）---


#%% --- 功能：模型与策略加载 --- [26-12-11; 11:59]
def resolve_checkpoint(results_dir, name):
    # [26-12-11; 13:29] 兼容 dqn.pt / dqn_latest.pt / dqn_snake.pt 三种旧命名。
    candidates = [
        results_dir / f"{name}.pt",
        results_dir / f"{name}_latest.pt",
        results_dir / f"{name}_snake.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def build_policy_factories(args, device):
    """返回 {name: factory(seed) -> policy(state, env)}。"""
    factories = {}
    if "random" in args.policies:
        def random_factory(seed):
            rng = np.random.default_rng(seed)
            return lambda _state, _env: int(rng.integers(0, ACTION_COUNT))
        factories["random"] = random_factory
    if "heuristic" in args.policies:
        factories["heuristic"] = lambda _seed: (
            lambda _state, env: heuristic_action(env))

    if "dqn" in args.policies:
        from dqn import DQNAgent
        path = Path(args.dqn_model) if args.dqn_model else resolve_checkpoint(
            Path(args.results_dir), "dqn")
        if path is None or not path.is_file():
            print(f"[skip] DQN checkpoint 不存在：{path}")
        else:
            agent = DQNAgent(device=device)
            agent.load(path)
            factories["dqn"] = lambda _seed: (
                lambda state, _env: agent.act(state, args.eval_epsilon))
            print(f"[dqn] {path}")

    if "ppo" in args.policies:
        from ppo import PPOAgent
        path = Path(args.ppo_model) if args.ppo_model else resolve_checkpoint(
            Path(args.results_dir), "ppo")
        if path is None or not path.is_file():
            print(f"[skip] PPO checkpoint 不存在：{path}")
        else:
            agent = PPOAgent(device=device)
            agent.load(path)
            factories["ppo"] = lambda _seed: (
                lambda state, _env: agent.act(
                    state, deterministic=not args.ppo_sample))
            print(f"[ppo] {path}")
    return factories


def read_training_records(results_dir):
    records = {}
    for algo in ("dqn", "ppo"):
        path = Path(results_dir) / f"{algo}_training_metadata.json"
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        keep = {}
        for key in ("algorithm", "episodes", "updates", "total_steps",
                    "total_timesteps", "seconds", "torch_version",
                    "numpy_version", "seed", "model", "log"):
            if key in payload:
                keep[key] = payload[key]
        records[algo] = keep
    return records
#%% --- 功能：模型与策略加载（结束）---


#%% --- 功能：输出 CSV / JSON / Markdown --- [26-12-11; 11:59]
DETAIL_FIELDS = (
    "seed", "policy", "episode", "score", "steps", "length", "return",
    "event", "target_type", "deadline", "overdue", "revisits",
    "steps_since_score",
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
    lines = ["# 单蛇评估", "",
             f"- episodes / seed: {summary['episodes']}",
             f"- eval seeds: {summary['eval_seeds']}",
             f"- 评估耗时: {summary['timing']['eval_seconds']:.2f}s",
             ""]
    lines += ["| policy | seeds | games | mean score | 95% CI | "
              "mean length | mean steps | collision | deadline | "
              "no progress | timeout |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name, item in summary["policies"].items():
        low, high = item["ci95_score"]
        rates = item["rates"]
        lines.append(
            f"| {name} | {len(item['seed_stability']['seeds'])} | "
            f"{item['episodes']} | {item['mean_score']:.2f} | "
            f"[{low:.1f}, {high:.1f}] | {item['mean_length']:.2f} | "
            f"{item['mean_steps']:.1f} | {rates['collision_rate']:.1%} | "
            f"{rates['deadline_rate']:.1%} | "
            f"{rates['no_progress_rate']:.1%} | "
            f"{rates['timeout_rate']:.1%} |")
    lines.append("")
    lines.append("## 多 seed 稳定性（各 seed 的平均分）")
    lines.append("")
    seeds = summary["eval_seeds"]
    lines.append("| policy | " + " | ".join(str(s) for s in seeds)
                 + " | mean ± std |")
    lines.append("|---|" + "---:|" * len(seeds) + "---|")
    for name, item in summary["policies"].items():
        stability = item["seed_stability"]
        values = stability["mean_score"]
        lines.append(
            f"| {name} | " + " | ".join(f"{v:.1f}" for v in values["values"])
            + f" | {values['mean']:.2f} ± {values['std']:.2f} |")
    lines.append("")
    lines.append("## 配对比较（同 seed 均值差）")
    lines.append("")
    lines.append("| A | B | mean diff | 95% CI | 结论 |")
    lines.append("|---|---|---:|---|---|")
    for item in summary["comparisons"]:
        low, high = item["ci95_diff"]
        lines.append(
            f"| {item['policy_a']} | {item['policy_b']} | "
            f"{item['mean_diff']:.2f} | [{low:.1f}, {high:.1f}] | "
            f"{item['winner']} |")
    lines.append("")
    lines.append("## 蛇长与生存")
    lines.append("")
    for name, item in summary["policies"].items():
        lines.append(f"- {name}: final length ↔ steps 相关系数 "
                     f"{item['length_steps_corr']:.3f}")
    lines.append("")
    if summary["training_records"]:
        lines.append("## 训练记录（来自 metadata）")
        lines.append("")
        for algo, record in summary["training_records"].items():
            lines.append(f"- {algo}: {record}")
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
#%% --- 功能：输出 CSV / JSON / Markdown（结束）---


#%% --- 功能：可选绘图 --- [26-12-11; 11:59]
def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plots] matplotlib 不可用，跳过绘图")
        return None
    return plt


def plot_policy_scores(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    names = list(summary["policies"])
    means = [summary["policies"][name]["mean_score"] for name in names]
    errors = [
        summary["policies"][name]["mean_score"]
        - summary["policies"][name]["ci95_score"][0] for name in names]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(names, means, yerr=errors, capsize=5, color="#2F6B5A")
    axis.set_ylabel("Mean score (95% CI)")
    axis.set_title("Single snake: policy comparison")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(output_dir) / "policy_scores.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_death_causes(rows, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    policies = sorted({row["policy"] for row in rows})
    categories = list(TERMINAL_EVENTS) + ["other"]
    data = {category: [] for category in categories}
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        count = max(1, len(subset))
        for category in TERMINAL_EVENTS:
            data[category].append(
                sum(1 for row in subset if row["event"] == category) / count)
        data["other"].append(
            sum(1 for row in subset if row["event"] not in TERMINAL_EVENTS)
            / count)
    fig, axis = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(policies))
    colors = {
        "collision": "#D7263D", "deadline": "#F28C28",
        "no_progress": "#6C8FD6", "timeout": "#82877F",
        "other": "#BFC6C8",
    }
    for category in categories:
        values = np.asarray(data[category])
        axis.bar(policies, values, bottom=bottom, label=category,
                 color=colors[category])
        bottom += values
    axis.set_ylabel("fraction of episodes")
    axis.set_title("Single snake: termination causes")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = Path(output_dir) / "death_causes.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_length_buckets(rows, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    policies = sorted({row["policy"] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        buckets = length_bucket_rows(subset)
        labels = [item["bucket"] for item in buckets]
        axes[0].plot(labels, [item["mean_steps"] for item in buckets],
                     marker="o", label=policy)
        axes[1].plot(labels, [item["mean_score"] for item in buckets],
                     marker="o", label=policy)
    axes[0].set_title("Final length vs survival steps")
    axes[0].set_ylabel("mean steps")
    axes[1].set_title("Final length vs score")
    axes[1].set_ylabel("mean score")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = Path(output_dir) / "length_buckets.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_seed_stability(summary, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    fig, axis = plt.subplots(figsize=(7, 4))
    for name, item in summary["policies"].items():
        stability = item["seed_stability"]["mean_score"]
        axis.plot(stability["values"], marker="o", label=name)
    axis.set_xlabel("eval seed index")
    axis.set_ylabel("mean score")
    axis.set_title("Single snake: seed stability")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = Path(output_dir) / "seed_stability.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_training_curves(results_dir, output_dir):
    plt = _pyplot()
    if plt is None:
        return
    dqn_path = Path(results_dir) / "dqn_training_log.csv"
    if dqn_path.is_file():
        with dqn_path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if rows:
            scores = np.asarray([float(row["score"]) for row in rows])
            window = min(50, max(1, len(scores)))
            smooth = np.convolve(scores, np.ones(window) / window,
                                 mode="valid")
            fig, axis = plt.subplots(figsize=(7, 4))
            axis.plot(smooth, color="#2F6B5A", label=f"score ({window} avg)")
            axis.set_xlabel("episode")
            axis.set_ylabel("score")
            axis.set_title("DQN training")
            axis.grid(alpha=0.25)
            fig.tight_layout()
            path = Path(output_dir) / "dqn_training.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"[plot] {path}")

    ppo_path = Path(results_dir) / "ppo_training_log.csv"
    if ppo_path.is_file():
        with ppo_path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if rows:
            fig, axis = plt.subplots(figsize=(7, 4))
            for key, label in (("mean_score", "mean score"),
                               ("max_score", "max score")):
                values = [float(row[key]) for row in rows
                          if row.get(key) not in (None, "")]
                if values:
                    axis.plot(values, label=label)
            axis.set_xlabel("update")
            axis.set_ylabel("score")
            axis.set_title("PPO training")
            axis.grid(alpha=0.25)
            axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            path = Path(output_dir) / "ppo_training.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"[plot] {path}")
#%% --- 功能：可选绘图（结束）---


#%% --- 功能：命令行与主流程 --- [26-12-11; 11:59]
def build_parser():
    parser = argparse.ArgumentParser(description="单蛇评估（不训练）")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-seeds", default="4321,4322,4323")
    parser.add_argument("--policies", default="dqn,ppo,random,heuristic",
                        help="逗号分隔：dqn,ppo,random,heuristic")
    parser.add_argument("--results-dir", default=str(_PACKAGE_DIR / "results"))
    parser.add_argument("--output-dir",
                        default=str(_PACKAGE_DIR / "results" / "eval_report"))
    parser.add_argument("--dqn-model", default=None)
    parser.add_argument("--ppo-model", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-epsilon", type=float, default=0.0,
                        help="DQN 评估时的 epsilon；0 表示确定性")
    parser.add_argument("--ppo-sample", action="store_true",
                        help="PPO 按策略分布采样（默认确定性 argmax）")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.policies = [name.strip() for name in args.policies.split(",")
                     if name.strip()]
    seeds = [int(value) for value in args.eval_seeds.split(",")
             if value.strip()]
    if not seeds or args.episodes <= 0:
        raise SystemExit("--eval-seeds / --episodes 必须为正")

    from common import resolve_device
    # [26-12-11; 13:29] 只有加载 DQN/PPO 时才解析 device，纯基线评估不需要 torch。
    device = (resolve_device(args.device)
              if any(name in args.policies for name in ("dqn", "ppo"))
              else None)
    load_start = time.perf_counter()
    factories = build_policy_factories(args, device)
    load_seconds = time.perf_counter() - load_start
    if not factories:
        raise SystemExit("没有可评估的策略：检查 checkpoint / --policies")

    rows = []
    eval_seconds = {}
    for seed in seeds:
        for name, factory in factories.items():
            start = time.perf_counter()
            env = make_env(seed=seed)
            policy = factory(seed)
            seed_rows = run_episodes(
                env, args.episodes, policy, policy_name=name, seed=seed)
            rows.extend(seed_rows)
            eval_seconds[name] = eval_seconds.get(name, 0.0) + (
                time.perf_counter() - start)
            print(f"[{name} seed={seed}] "
                  f"mean={np.mean([row['score'] for row in seed_rows]):.2f}")

    summary = {
        "episodes": args.episodes,
        "eval_seeds": seeds,
        "policies": {},
        "comparisons": [],
        "timing": {
            "load_seconds": load_seconds,
            "eval_seconds": sum(eval_seconds.values()),
            "eval_seconds_by_policy": eval_seconds,
        },
        "training_records": read_training_records(args.results_dir),
    }
    per_policy_seed_scores = {}
    for name in factories:
        policy_rows = [row for row in rows if row["policy"] == name]
        per_seed = {}
        for seed in seeds:
            seed_rows = [row for row in policy_rows
                         if row["seed"] == seed]
            per_seed[seed] = summarize(seed_rows)
        item = summarize(policy_rows)
        item["seed_stability"] = aggregate_seed_stats(per_seed)
        summary["policies"][name] = item
        per_policy_seed_scores[name] = {
            seed: per_seed[seed]["mean_score"] for seed in seeds}

    summary["comparisons"] = compare_policies(per_policy_seed_scores)
    summary["timing"]["games_per_second"] = (
        len(rows) / summary["timing"]["eval_seconds"]
        if summary["timing"]["eval_seconds"] > 0 else 0.0)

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
        plot_policy_scores(summary, output_dir)
        plot_death_causes(rows, output_dir)
        plot_length_buckets(rows, output_dir)
        plot_seed_stability(summary, output_dir)
        plot_training_curves(args.results_dir, output_dir)

    print(f"details: {csv_path}")
    print(f"summary: {json_path}")
    print(f"markdown: {md_path}")
    for item in summary["comparisons"]:
        low, high = item["ci95_diff"]
        print(f"{item['policy_a']} - {item['policy_b']}: "
              f"{item['mean_diff']:.2f} [{low:.2f}, {high:.2f}] -> "
              f"{item['winner']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#%% --- 功能：命令行与主流程（结束）---

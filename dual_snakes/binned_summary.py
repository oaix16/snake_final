# [26-12-12; 03:12] 新建：把各算法训练日志压成“环境步 / update / episode”分桶摘要。
"""训练日志分桶摘要：输出 100k 环境步粗桶，以及 PPO 100 updates / DQN 1000 局细桶。

用法：
    python snake_final/dual_snakes/binned_summary.py \
        --results-dir snake_final/dual_snakes/results

输出：
    results/binned_summary.csv
    results/binned_summary.md

DQN 日志有每局 score/length/steps/return；PPO 日志只有 update 级 score/steps，
因此 PPO 的 length 留空，mean_steps 用“新增 steps / 新增 episodes”估计。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ALGOS = ("dqn_base", "dqn_om", "ppo_base", "ppo_om")


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def number(row, key, default=0.0):
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return default
    return value if value == value else default  # NaN -> default


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def fmt(value, digits=2):
    return "" if value is None else f"{value:.{digits}f}"


def dqn_buckets(rows, step_bin, episode_bin):
    parsed = []
    for row in rows:
        parsed.append({
            "episode": int(number(row, "episode")),
            "global_step": int(number(row, "global_step")),
            "steps": int(number(row, "steps")),
            "score": number(row, "score_A") + number(row, "score_B"),
            "length_A": number(row, "length_A"),
            "length_B": number(row, "length_B"),
            "return": number(row, "return_A") + number(row, "return_B"),
        })
    parsed.sort(key=lambda item: item["global_step"])

    def aggregate(items, unit, label):
        positive_lengths = [value for item in items
                            for value in (item["length_A"], item["length_B"])
                            if value > 0]
        return {
            "algo": "",
            "bin_unit": unit,
            "bin": label,
            "episodes": len(items),
            "env_steps": sum(item["steps"] for item in items),
            "mean_score": mean([item["score"] for item in items]),
            # DQN 死亡时 env.length=0；这里只统计仍存活/非零长度。
            "mean_length": mean(positive_lengths),
            "mean_steps": mean([item["steps"] for item in items]),
            "mean_return": mean([item["return"] for item in items]),
        }

    step_groups = {}
    for item in parsed:
        step_groups.setdefault(item["global_step"] // step_bin, []).append(item)
    step_rows = [
        aggregate(items, f"{step_bin} steps",
                  f"{key * step_bin}-{(key + 1) * step_bin}")
        for key, items in sorted(step_groups.items())
    ]

    episode_rows = []
    for start in range(0, len(parsed), episode_bin):
        items = parsed[start:start + episode_bin]
        episode_rows.append(aggregate(
            items, f"{episode_bin} episodes",
            f"{start + 1}-{start + len(items)}"))
    return step_rows, episode_rows


def ppo_buckets(rows, step_bin, update_bin):
    parsed = []
    prev_episodes = prev_steps = 0
    for row in rows:
        episodes = int(number(row, "episodes"))
        steps = int(number(row, "steps"))
        new_episodes = max(1, episodes - prev_episodes)
        new_steps = max(0, steps - prev_steps)
        score = number(row, "mean_total")
        if score == 0:
            score = (number(row, "score_A")
                     + number(row, "score_B")) / 2
        parsed.append({
            "update": int(number(row, "update")),
            "episodes": new_episodes,
            "steps": new_steps,
            "score": score,
            "steps_per_episode": new_steps / new_episodes,
        })
        prev_episodes, prev_steps = episodes, steps

    def aggregate(items, unit, label):
        total_episodes = sum(item["episodes"] for item in items)
        total_steps = sum(item["steps"] for item in items)
        weighted_score = sum(
            item["score"] * item["episodes"] for item in items) / max(
                1, total_episodes)
        return {
            "algo": "",
            "bin_unit": unit,
            "bin": label,
            "episodes": total_episodes,
            "env_steps": total_steps,
            "mean_score": weighted_score,
            "mean_length": None,
            "mean_steps": total_steps / max(1, total_episodes),
            "mean_return": None,
        }

    step_groups = {}
    for item in parsed:
        step_groups.setdefault(item["update"] * 2048 // step_bin,
                               []).append(item)
    step_rows = [
        aggregate(items, f"{step_bin} steps",
                  f"{key * step_bin}-{(key + 1) * step_bin}")
        for key, items in sorted(step_groups.items())
    ]

    update_rows = []
    for key in sorted({(item["update"] - 1) // update_bin
                       for item in parsed}):
        items = [item for item in parsed
                 if (item["update"] - 1) // update_bin == key]
        update_rows.append(aggregate(
            items, f"{update_bin} updates",
            f"{key * update_bin + 1}-{(key + 1) * update_bin}"))
    return step_rows, update_rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="snake_final/dual_snakes/results")
    parser.add_argument("--step-bin", type=int, default=100000)
    parser.add_argument("--update-bin", type=int, default=100)
    parser.add_argument("--episode-bin", type=int, default=1000)
    args = parser.parse_args(argv)
    results = Path(args.results_dir)

    rows = []
    ppo_detail = {}
    dqn_detail = {}
    for algo in ALGOS:
        if algo.startswith("ppo"):
            step_rows, detail = ppo_buckets(
                read_csv(results / f"{algo}_log.csv"),
                args.step_bin, args.update_bin)
            ppo_detail[algo] = detail
        else:
            step_rows, detail = dqn_buckets(
                read_csv(results / f"{algo}_log.csv"),
                args.step_bin, args.episode_bin)
            dqn_detail[algo] = detail
        for item in step_rows:
            item["algo"] = algo
        rows.extend(step_rows)

    fields = ("algo", "bin_unit", "bin", "episodes", "env_steps",
              "mean_score", "mean_length", "mean_steps", "mean_return")
    csv_path = results / "binned_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            writer.writerow({key: fmt(item[key]) if key.startswith("mean_")
                             else item[key] for key in fields})

    md = ["# 训练分桶摘要", "",
          f"- 粗粒度：{args.step_bin} 环境步",
          f"- PPO 细粒度：{args.update_bin} updates",
          f"- DQN 细粒度：{args.episode_bin} episodes", "",
          "PPO 的 length 未在训练日志中记录，用 `—` 表示；"
          "PPO 的 mean_steps = 新增 steps / 新增 episodes。"
          "DQN 死亡时 env.length=0，mean_length 只统计非零长度。", ""]
    md += ["## 粗粒度：环境步", "",
           "| algo | bin | episodes | env steps | mean score | mean length | mean steps |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for item in rows:
        md.append(
            f"| {item['algo']} | {item['bin']} | {item['episodes']} | "
            f"{item['env_steps']} | {fmt(item['mean_score'])} | "
            f"{fmt(item['mean_length']) or '—'} | {fmt(item['mean_steps'])} |")
    for algo, detail in {**ppo_detail, **dqn_detail}.items():
        md += ["", f"## {algo}：细粒度", "",
               "| bin | episodes | env steps | mean score | mean length | mean steps |",
               "|---|---:|---:|---:|---:|---:|"]
        for item in detail:
            md.append(
                f"| {item['bin']} | {item['episodes']} | {item['env_steps']} | "
                f"{fmt(item['mean_score'])} | "
                f"{fmt(item['mean_length']) or '—'} | {fmt(item['mean_steps'])} |")
    md_path = results / "binned_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"MD : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

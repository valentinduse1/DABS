"""Reward computation, round logging, and campaign plots."""

import json
import time
from pathlib import Path
from typing import List, Optional

from dabs.feature_extractor import FuzzerStats, SchedulerFeatures, parse_fuzzer_stats


def compute_reward(
    before: SchedulerFeatures,
    after: SchedulerFeatures,
    w_crash:    float = 8.0,
    w_funcseeds: float = 3.0,
    w_paths:    float = 0.5,
    w_cov:      float = 1.0,
    stagnation_penalty: float = 0.3,
) -> float:
    """Compute the scalar reward for a scheduling round."""
    d_crash     = after.crash_file_count   - before.crash_file_count
    d_funcseed  = after.function_seed_count - before.function_seed_count
    d_paths     = after.paths_total        - before.paths_total
    d_cov       = after.bitmap_cvg         - before.bitmap_cvg

    reward = (
        w_crash    * max(d_crash,    0)
        + w_funcseeds * max(d_funcseed, 0)
        + w_paths   * max(d_paths,   0)
        + w_cov     * max(d_cov,     0.0)
    )

    if d_crash <= 0 and d_funcseed <= 0 and d_paths <= 0:
        reward -= stagnation_penalty

    return float(reward) / 100.0

class RoundLogger:
    """Appends one JSON record per round."""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        round_idx: int,
        action: int,
        action_name: str,
        features_before: SchedulerFeatures,
        features_after: SchedulerFeatures,
        reward: float,
        ucb_scores: Optional[List[float]] = None,
        phase_name: str = "",
    ) -> None:
        record = {
            "round":         round_idx,
            "timestamp":     time.time(),
            "action":        action,
            "action_name":   action_name,
            "phase":         phase_name,
            "reward":        reward,
            "ucb_scores":    ucb_scores,
            "before":        _features_to_dict(features_before),
            "after":         _features_to_dict(features_after),
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")


def _features_to_dict(f: SchedulerFeatures) -> dict:
    return {
        "paths_total":              f.paths_total,
        "paths_favored":            f.paths_favored,
        "pending_favs":             f.pending_favs,
        "bitmap_cvg":               f.bitmap_cvg,
        "unique_crashes":           f.unique_crashes,
        "crash_file_count":         f.crash_file_count,
        "unique_hangs":             f.unique_hangs,
        "exec_speed":               f.exec_speed,
        "max_depth":                f.max_depth,
        "elapsed_sec":              f.elapsed_sec,
        "stagnation_sec":           f.stagnation_sec,
        "path_growth_rate":         f.path_growth_rate,
        "coverage_growth_rate":     f.coverage_growth_rate,
        "pending_favored_ratio":    f.pending_favored_ratio,
        "cov_seed_ratio":           f.cov_seed_ratio,
        "fertile_seed_ratio":       f.fertile_seed_ratio,
        "crash_parent_ratio":       f.crash_parent_ratio,
        "function_seed_count":      f.function_seed_count,
        "function_seed_ratio":      f.function_seed_ratio,
        "mean_target_distance_norm": f.mean_target_distance_norm,
        "phase":                    f.phase,
        "total_seeds":              f.total_seeds,
    }

def plot_campaign(log_path: str, out_png: str) -> None:
    """Generate a summary plot from a rounds.jsonl log."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return

    records = []
    with open(log_path) as f:
        for line in f:
            records.append(json.loads(line))

    rounds     = [r["round"]          for r in records]
    rewards    = [r["reward"]         for r in records]
    paths      = [r["after"]["paths_total"]  for r in records]
    crashes    = [r["after"].get("crash_file_count",
                                  r["after"].get("unique_crashes", 0))
                  for r in records]
    func_seeds = [r["after"].get("function_seed_count", 0) for r in records]
    actions    = [r["action_name"]    for r in records]
    cum_r      = [sum(rewards[: i + 1]) for i in range(len(rewards))]

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    axes[0].plot(rounds, cum_r, marker="o", linewidth=1)
    axes[0].set_ylabel("Cumulative reward")

    ax1b = axes[1].twinx()
    axes[1].plot(rounds, paths, marker="s", color="orange", linewidth=1, label="paths")
    ax1b.plot(rounds, crashes, marker="^", color="red", linewidth=1, label="crashes (files)")
    axes[1].set_ylabel("Paths total")
    ax1b.set_ylabel("Crash file count")

    axes[2].plot(rounds, func_seeds, marker="D", color="green", linewidth=1,
                 label="function seeds")
    axes[2].set_ylabel("Function seed count")
    axes[2].legend(loc="upper left", fontsize=7)

    from dabs.linucb_agent import ACTION_NAMES
    colors = plt.cm.Set1.colors  # type: ignore[attr-defined]
    for i, name in enumerate(ACTION_NAMES):
        ys = [1 if a == name else 0 for a in actions]
        axes[3].bar(rounds, ys, bottom=[i] * len(rounds),
                    color=colors[i % len(colors)], label=name, alpha=0.7)
    axes[3].set_ylabel("Action chosen")
    axes[3].set_xlabel("Round")
    axes[3].legend(loc="upper left", fontsize=7)

    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    print(f"Saved plot → {out_png}")

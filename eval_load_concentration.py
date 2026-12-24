"""Evaluate load concentration, PRB demand, congestion, and user-level fairness.

Supports both learned checkpoints (--run-dir) and Fixed CIO (--policy static_cio).
Computes Table VIII metrics (LB, Excess, Peak PRBs, Total PRBs, and snapshot-level
joint peak+total increases relative to Fixed CIO) and Appendix B metrics across
per-cell PRB capacities (Allocated PRBs, Shortfall PRBs, Throughput, Unmet demand,
and paired user-level rate/fairness changes relative to Fixed CIO).
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from agent.attention_data import observation_to_attention_inputs
from utils.experiment_utils import (
    baseline_step, collect_targets, load_actor, load_environment, make_actor_step,
    read_json, set_cpu_threads, write_json,
)

DEMAND_BPS = 1_024_000.0
DEFAULT_BUDGETS = {
    "map": (50, 32, 25, 21),
    "site_a": (50, 59, 48, 40),
    "site_b": (50, 248, 198, 165),
    "site_c": (50, 146, 117, 98),
}
GROUPS = ("low", "middle", "high")


def rank_weights(rates):
    """Exact 20/60/20 group weights with equal weight sharing for tied users."""
    _, index, counts = np.unique(np.round(rates, 6), return_inverse=True, return_counts=True)
    start = counts.cumsum() - counts
    cuts = len(rates) * np.array([0.0, 0.2, 0.8, 1.0])
    overlap = np.diff(np.clip(cuts[:, None] - start, 0.0, counts), axis=0)
    return (overlap / counts)[:, index] / np.diff(cuts)[:, None]


def compare_user_rates(fixed_rates, current_rates):
    """Compare modeled per-user rates against Fixed CIO within the same snapshot."""
    weights = rank_weights(fixed_rates)
    delta = current_rates - fixed_rates
    mean_sq = float(np.mean(current_rates ** 2))
    jain = float((np.mean(current_rates) ** 2) / mean_sq) if mean_sq > 0.0 else 1.0
    fixed_sq = float(np.mean(fixed_rates ** 2))
    fixed_jain = float((np.mean(fixed_rates) ** 2) / fixed_sq) if fixed_sq > 0.0 else 1.0
    result = {
        "throughput_mbps": float(current_rates.sum() / 1e6),
        "delta_throughput_mbps": float(delta.sum() / 1e6),
        "jain": jain,
        "delta_jain": jain - fixed_jain,
    }
    for name, w in zip(GROUPS, weights):
        result[name + "_kbps"] = float(w.dot(current_rates) / 1e3)
        result[name + "_delta_kbps"] = float(w.dot(delta) / 1e3)
    return result


def _snapshot_resources(env):
    users = env.active_devices
    cells = np.asarray([int(u["connected_bs"]["id"]) - 1 for u in users], dtype=np.int64)
    prbs = np.asarray([int(u["required_prbs"]) for u in users], dtype=np.float64)
    rates = np.asarray([float(u["rate_per_prb"]) for u in users], dtype=np.float64)
    cell_req = np.bincount(cells, weights=prbs, minlength=3).astype(np.float64)
    full_rates = prbs * rates
    return cells, cell_req, full_rates


def _served_rates(cells, cell_req, full_rates, budget):
    scales = np.minimum(1.0, float(budget) / np.maximum(cell_req, 1.0))
    return np.minimum(DEMAND_BPS, full_rates * scales[cells])


def _replay_policy(targets, select_factory, seed, budgets):
    records = []
    for index, target in enumerate(targets):
        env = load_environment(target)
        try:
            observation, _ = env.reset(seed=seed + index)
            history = deque([observation_to_attention_inputs(env, observation)], maxlen=64)
            select = select_factory(env, seed + index)
            steps = []
            done = False
            while not done:
                observation, _, terminal, truncated, info = env.step(select(history))
                history.append(observation_to_attention_inputs(env, observation))
                cells, cell_req, full_rates = _snapshot_resources(env)
                steps.append({
                    "load_std": float(-info["load_balance"]),
                    "cells": cells,
                    "req": cell_req,
                    "full_rates": full_rates,
                    "n_users": len(cells),
                })
                done = terminal or truncated
            records.append((target["scenario_id"], steps))
        finally:
            env.close()
    return records


def _infer_scene(args, targets):
    if args.scene:
        return args.scene
    if args.run_dir:
        for part in reversed(Path(args.run_dir).parts):
            if part in DEFAULT_BUDGETS:
                return part
    if all(t["kind"] == "map" for t in targets):
        return "map"
    return None


def evaluate(args):
    set_cpu_threads(2)
    targets = collect_targets(args)
    scene = _infer_scene(args, targets)
    if args.budgets:
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
    elif scene in DEFAULT_BUDGETS:
        budgets = DEFAULT_BUDGETS[scene]
    else:
        budgets = (50,)

    summary = None
    checkpoint_step = 0
    if args.policy == "static_cio":
        select_factory = lambda env, s: baseline_step("static_cio", env, s)
    else:
        directory = Path(args.run_dir)
        summary = read_json(directory / "checkpoint_summary.json")
        checkpoint = Path(summary["selected_checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = directory / checkpoint
        checkpoint_step = int(summary["selected"]["step"])
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        actor, norm, config, kind = load_actor(checkpoint, device)
        actor_step = make_actor_step(actor, norm, config, kind, device)
        select_factory = lambda env, s: actor_step

    policy_windows = _replay_policy(targets, select_factory, args.seed, budgets)
    fixed_windows = (
        policy_windows if args.policy == "static_cio"
        else _replay_policy(targets, lambda env, s: baseline_step("static_cio", env, s), args.seed, budgets)
    )

    episodes = []
    for (scenario_id, steps), (ref_id, ref_steps) in zip(policy_windows, fixed_windows):
        assert scenario_id == ref_id and len(steps) == len(ref_steps)
        stds, excess, peaks, totals, joints = [], [], [], [], []
        by_budget = {b: [] for b in budgets}
        for cur, ref in zip(steps, ref_steps):
            q, q0 = cur["req"], ref["req"]
            mean_q = float(q.mean())
            stds.append(cur["load_std"])
            peaks.append(float(q.max()))
            totals.append(float(q.sum()))
            if mean_q > 0.0:
                excess.append(float(q.max() / mean_q - 1.0))
            var_cur = float(3.0 * np.dot(q, q) - q.sum() ** 2)
            var_ref = float(3.0 * np.dot(q0, q0) - q0.sum() ** 2)
            joints.append(float(var_cur < var_ref and q.max() > q0.max() and q.sum() > q0.sum()))
            for b in budgets:
                cur_rates = _served_rates(cur["cells"], q, cur["full_rates"], b)
                ref_rates = _served_rates(ref["cells"], q0, ref["full_rates"], b)
                allocated = float(np.minimum(q, b).sum())
                shortfall = float(np.maximum(q - b, 0.0).sum())
                offered_mbps = float(cur["n_users"] * DEMAND_BPS / 1e6)
                throughput = float(cur_rates.sum() / 1e6)
                fair = compare_user_rates(ref_rates, cur_rates)
                by_budget[b].append({
                    "allocated_prbs": allocated,
                    "shortfall_prbs": shortfall,
                    "throughput_mbps": throughput,
                    "unmet_mbps": offered_mbps - throughput,
                    "overload_cell_frac": float(np.mean(q > b)),
                    "bottom20_kbps": fair["low_kbps"],
                    "middle60_kbps": fair["middle_kbps"],
                    "top20_kbps": fair["high_kbps"],
                    "bottom20_delta_kbps": fair["low_delta_kbps"],
                    "middle60_delta_kbps": fair["middle_delta_kbps"],
                    "top20_delta_kbps": fair["high_delta_kbps"],
                    "jain": fair["jain"],
                    "delta_jain": fair["delta_jain"],
                    "delta_throughput_mbps": fair["delta_throughput_mbps"],
                })
        budget_means = {
            str(b): {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
            for b, rows in by_budget.items()
        }
        episodes.append({
            "scenario_id": scenario_id,
            "steps": len(steps),
            "mean_load_std": float(np.mean(stds)),
            "mean_excess_peak_load": float(np.mean(excess)) if excess else 0.0,
            "mean_peak_prbs": float(np.mean(peaks)),
            "mean_total_prbs": float(np.mean(totals)),
            "joint_peak_total_increase_frac": float(np.mean(joints)),
            "mean_cell_load": float(np.mean(totals) / 150.0),
            "mean_max_cell_load": float(np.mean(peaks) / 50.0),
            "by_budget": budget_means,
        })

    score = float(np.mean([row["mean_load_std"] for row in episodes]))
    if summary is not None and "test_mean_load_std" in summary.get("selected", {}):
        if not np.isclose(score, summary["selected"]["test_mean_load_std"], rtol=1e-6, atol=1e-7):
            raise ValueError("Selected-checkpoint replay differs from saved test evaluation")

    agg_budgets = {
        str(b): {
            k: float(np.mean([ep["by_budget"][str(b)][k] for ep in episodes]))
            for k in episodes[0]["by_budget"][str(b)]
        }
        for b in budgets
    }
    payload = {
        "seed": args.seed,
        "scene": scene,
        "policy": args.policy or (summary.get("method") if summary else "learned"),
        "checkpoint_step": checkpoint_step,
        "budgets": list(budgets),
        "episodes": episodes,
        "mean_load_std": score,
        "mean_excess_peak_load": float(np.mean([row["mean_excess_peak_load"] for row in episodes])),
        "mean_peak_prbs": float(np.mean([row["mean_peak_prbs"] for row in episodes])),
        "mean_total_prbs": float(np.mean([row["mean_total_prbs"] for row in episodes])),
        "joint_peak_total_increase_frac": float(np.mean([row["joint_peak_total_increase_frac"] for row in episodes])),
        "by_budget": agg_budgets,
    }
    write_json(args.output, payload)
    print(
        "LB=%.2f excess=%.2f%% peak=%.2f total=%.2f output=%s"
        % (score * 100.0, payload["mean_excess_peak_load"] * 100.0,
           payload["mean_peak_prbs"], payload["mean_total_prbs"], args.output),
        flush=True,
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="Learned run directory containing checkpoint_summary.json")
    src.add_argument("--policy", choices=("static_cio",), help="Evaluate Fixed CIO baseline")
    parser.add_argument("--env", help="Map YAML, directory, or MRO window")
    parser.add_argument("--env-list", help="JSON environment path list")
    parser.add_argument("--scene", choices=("map", "site_a", "site_b", "site_c"), default=None)
    parser.add_argument("--budgets", default=None, help="Comma-separated per-cell PRB capacities")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    evaluate(parser.parse_args())

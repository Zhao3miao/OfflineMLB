"""Evaluate frozen policies under heterogeneous traffic demands and PRB allocation rules.

Reproduces Table IX (Fixed, Mild, High variance, Spatial skew) and Appendix C Table V
(Proportional, Max--min, Fractional allocation at calibrated critical capacity rho=1)
without modifying policy weights or association trajectories.
"""
import argparse
from collections import deque
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch

from agent.attention_data import observation_to_attention_inputs
from utils.experiment_utils import (
    baseline_step, collect_targets, load_actor, load_environment, make_actor_step,
    read_json, set_cpu_threads, write_json,
)

NOMINAL_DEMAND_BPS = 1_024_000.0
PROFILES = ("fixed", "het_mild", "het_high_var", "het_spatial_skew")
ALLOC_RULES = ("proportional", "max_min_prb", "continuous_prb")
SPATIAL_PERMS = tuple(itertools.permutations((0.75, 1.00, 1.25)))
CRITICAL_BUDGETS = {"map": 25, "site_a": 48, "site_b": 198, "site_c": 117}


def deterministic_uniform(key_str):
    digest = hashlib.sha256(key_str.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def waterfill_prbs(demanded_prbs, budget):
    """Exact vectorized Max--min (water-filling) PRB allocation for one cell."""
    r = np.asarray(demanded_prbs, dtype=np.float64)
    num_draws, n = r.shape
    if n == 0 or budget <= 0.0:
        return np.zeros_like(r)
    s = np.sort(r, axis=1)
    prefix = np.zeros((num_draws, n + 1), dtype=np.float64)
    np.cumsum(s, axis=1, out=prefix[:, 1:])
    remaining = np.arange(n, 0, -1, dtype=np.float64)[None, :]
    thresholds = prefix[:, :-1] + remaining * s
    satisfied = np.sum(thresholds <= float(budget), axis=1)
    water = np.full(num_draws, np.inf, dtype=np.float64)
    congested = satisfied < n
    if np.any(congested):
        m = satisfied[congested]
        rows = np.nonzero(congested)[0]
        water[congested] = np.maximum(0.0, float(budget) - prefix[rows, m]) / (n - m)
    return np.minimum(r, water[:, None])


class WindowDemandGenerator:
    """Deterministic per-user persistent demand generator shared across policies."""

    def __init__(self, scene_key, scenario_id, num_draws_iid=10, spatial_repeats=2):
        self.scene_key = str(scene_key)
        self.scenario_id = str(scenario_id)
        self.num_draws_iid = int(num_draws_iid)
        self.spatial_repeats = int(spatial_repeats)
        self._cache = {}

    def _ue_draws(self, profile, uid):
        key = (profile, uid)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if profile == "fixed":
            vals = np.array([NOMINAL_DEMAND_BPS], dtype=np.float64)
        elif profile == "het_mild":
            vals = np.empty(self.num_draws_iid, dtype=np.float64)
            for d in range(self.num_draws_iid):
                u = deterministic_uniform("%s|%s|het_mild|%d|%s" % (self.scene_key, self.scenario_id, d, uid))
                vals[d] = 512_000.0 if u < 0.25 else (1_024_000.0 if u < 0.75 else 1_536_000.0)
        elif profile == "het_high_var":
            vals = np.empty(self.num_draws_iid, dtype=np.float64)
            for d in range(self.num_draws_iid):
                u = deterministic_uniform("%s|%s|het_high_var|%d|%s" % (self.scene_key, self.scenario_id, d, uid))
                vals[d] = 256_000.0 if u < 0.40 else (1_024_000.0 if u < 0.80 else 2_560_000.0)
        elif profile == "het_spatial_skew":
            total = len(SPATIAL_PERMS) * self.spatial_repeats
            vals = np.empty(total, dtype=np.float64)
            for d in range(total):
                u = deterministic_uniform("%s|%s|het_spatial_skew|%d|%s" % (self.scene_key, self.scenario_id, d, uid))
                vals[d] = (0.5 if u < 0.25 else (1.0 if u < 0.75 else 1.5)) * NOMINAL_DEMAND_BPS
        else:
            raise ValueError("Unknown demand profile: %s" % profile)
        self._cache[key] = vals
        return vals

    def demands_for_step(self, profile, user_ids, best_cells=None):
        n = len(user_ids)
        if profile == "fixed":
            return np.full((1, n), NOMINAL_DEMAND_BPS, dtype=np.float64)
        if n == 0:
            draws = len(SPATIAL_PERMS) * self.spatial_repeats if profile == "het_spatial_skew" else self.num_draws_iid
            return np.zeros((draws, 0), dtype=np.float64)
        matrix = np.stack([self._ue_draws(profile, uid) for uid in user_ids], axis=1)
        if profile == "het_spatial_skew":
            best = np.asarray(best_cells, dtype=np.int64)
            mult = np.empty_like(matrix)
            idx = 0
            for perm in SPATIAL_PERMS:
                row_mult = np.asarray(perm, dtype=np.float64)[best]
                for _ in range(self.spatial_repeats):
                    mult[idx] = row_mult
                    idx += 1
            matrix = matrix * mult
        return matrix


def evaluate_snapshot(cells, rates, demands_bps, budget, rule):
    if rule == "continuous_prb":
        wanted = demands_bps / rates[None, :]
    else:
        wanted = np.ceil(demands_bps / rates[None, :])
    cell_eye = np.eye(3, dtype=np.float64)[cells]
    cell_qty = wanted @ cell_eye
    load_std = float(np.mean(np.std(cell_qty / 50.0, axis=1, ddof=0)))
    if rule == "max_min_prb":
        alloc = np.empty_like(wanted)
        for c in range(3):
            mask = cells == c
            if np.any(mask):
                alloc[:, mask] = waterfill_prbs(wanted[:, mask], budget)
    else:
        alloc = wanted * np.minimum(1.0, float(budget) / np.maximum(cell_qty[:, cells], 1e-12))
    served = np.minimum(demands_bps, alloc * rates[None, :])
    unmet_mbps = float(np.mean(np.maximum(0.0, demands_bps - served).sum(axis=1) / 1e6))
    return load_std, unmet_mbps


def _infer_scene(args, targets):
    if args.scene:
        return args.scene
    if args.run_dir:
        for part in reversed(Path(args.run_dir).parts):
            if part in CRITICAL_BUDGETS:
                return part
    if all(t["kind"] == "map" for t in targets):
        return "map"
    return None


def evaluate(args):
    set_cpu_threads(2)
    targets = collect_targets(args)
    scene = _infer_scene(args, targets)
    budget = int(args.budget) if args.budget is not None else CRITICAL_BUDGETS.get(scene, 50)
    scene_key = args.demand_scene_key or scene or "map"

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

    episodes = []
    for index, target in enumerate(targets):
        env = load_environment(target)
        generator = WindowDemandGenerator(scene_key, target["scenario_id"])
        try:
            observation, _ = env.reset(seed=args.seed + index)
            history = deque([observation_to_attention_inputs(env, observation)], maxlen=64)
            select = select_factory(env, args.seed + index)
            step_lb = {p: [] for p in PROFILES}
            step_unmet = {(r, p): [] for r in ALLOC_RULES for p in PROFILES}
            done = False
            while not done:
                observation, _, terminal, truncated, info = env.step(select(history))
                history.append(observation_to_attention_inputs(env, observation))
                users = env.active_devices
                cells = np.asarray([int(u["connected_bs"]["id"]) - 1 for u in users], dtype=np.int64)
                rates = np.asarray([float(u["rate_per_prb"]) for u in users], dtype=np.float64)
                user_ids = [u["id"] for u in users]
                best_cells = np.asarray([
                    max((int(bs) - 1 for bs, ok in u["measurement_mask"].items() if ok),
                        key=lambda c, u=u: u["rsrp_measurements"][c + 1])
                    for u in users
                ], dtype=np.int64)
                for p in PROFILES:
                    demands = generator.demands_for_step(p, user_ids, best_cells)
                    for r in ALLOC_RULES:
                        lb_std, unmet = evaluate_snapshot(cells, rates, demands, budget, r)
                        if r == "proportional":
                            step_lb[p].append(lb_std)
                        step_unmet[(r, p)].append(unmet)
                done = terminal or truncated
            episodes.append({
                "scenario_id": target["scenario_id"],
                "steps": len(step_lb["fixed"]),
                "lb": {p: float(np.mean(step_lb[p]) * 100.0) for p in PROFILES},
                "unmet_mbps": {
                    r: {p: float(np.mean(step_unmet[(r, p)])) for p in PROFILES}
                    for r in ALLOC_RULES
                },
            })
        finally:
            env.close()

    agg_lb = {p: float(np.mean([ep["lb"][p] for ep in episodes])) for p in PROFILES}
    if summary is not None and "test_mean_load_std" in summary.get("selected", {}):
        if not np.isclose(agg_lb["fixed"] / 100.0, summary["selected"]["test_mean_load_std"], rtol=1e-6, atol=1e-7):
            raise ValueError("Fixed-demand replay differs from saved test evaluation")
    agg_unmet = {
        r: {p: float(np.mean([ep["unmet_mbps"][r][p] for ep in episodes])) for p in PROFILES}
        for r in ALLOC_RULES
    }
    payload = {
        "seed": args.seed,
        "scene": scene,
        "policy": args.policy or (summary.get("method") if summary else "learned"),
        "checkpoint_step": checkpoint_step,
        "critical_budget": budget,
        "episodes": episodes,
        "lb": agg_lb,
        "unmet_mbps": agg_unmet,
    }
    write_json(args.output, payload)
    print(
        "LB fixed=%.2f mild=%.2f high_var=%.2f spatial=%.2f output=%s"
        % (agg_lb["fixed"], agg_lb["het_mild"], agg_lb["het_high_var"], agg_lb["het_spatial_skew"], args.output),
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
    parser.add_argument("--demand-scene-key", default=None, help="Optional scene key for demand draw hashing")
    parser.add_argument("--budget", type=int, default=None, help="Per-cell PRB budget for unmet-demand rules")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    evaluate(parser.parse_args())

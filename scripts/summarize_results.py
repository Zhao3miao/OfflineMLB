"""Summarize public five-seed results and regenerate chapter-5 figure source data."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from utils.experiment_utils import read_json, t_ci95_half_width, write_json

SEEDS = (42, 233, 666, 888, 999)
SCENE_ORDER = ("map", "site_a", "site_b", "site_c")
PUBLIC_RUN_ROOTS = ("main", "ablation", "history", "rollout_count", "load_concentration")
LOAD_CONC_METHODS = ("static_cio", "sac_h1", "sac_h5", "link_mvd_h5", "pm_gain_h5")
HET_METHODS = ("static_cio", "sac_h1", "sac_h5", "transformer_sac_h5", "cql_h1", "iql_h1", "link_mvd_h5")
HET_BEST_BASELINE = {
    "map": "sac_h5",
    "site_a": "transformer_sac_h5",
    "site_b": "sac_h1",
    "site_c": "transformer_sac_h5",
}
HET_PROFILES = ("fixed", "het_mild", "het_high_var", "het_spatial_skew")
HET_ALLOC_RULES = ("proportional", "max_min_prb", "continuous_prb")


def _stats(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "seeds": int(len(arr)),
        "mean": float(np.mean(arr)) if len(arr) else float("nan"),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci95": t_ci95_half_width(arr),
    }


def _fmt(stat, deterministic=False):
    val = stat["mean"]
    if abs(val) < 0.005:
        val = 0.0
    if deterministic or stat["ci95"] < 1e-8:
        return "%.2f" % val
    return "%.2f ± %.2f" % (val, stat["ci95"])


def _summarize_load_concentration(root, scenes_map):
    lc_root = root / "load_concentration"
    if not lc_root.is_dir():
        return None
    resource_rows = []
    service_rows = []
    fairness_rows = []
    for scene in SCENE_ORDER:
        label = scenes_map[scene]
        for method in LOAD_CONC_METHODS:
            evals = []
            for seed in SEEDS:
                path = lc_root / scene / method / ("seed_%d" % seed) / "evaluation.json"
                if path.is_file():
                    evals.append(read_json(path))
            if not evals:
                continue
            lb_vals = [e["mean_load_std"] * 100.0 for e in evals]
            exc_vals = [e["mean_excess_peak_load"] * 100.0 for e in evals]
            peak_vals = [e["mean_peak_prbs"] for e in evals]
            tot_vals = [e["mean_total_prbs"] for e in evals]
            joint_vals = [e.get("joint_peak_total_increase_frac", 0.0) * 100.0 for e in evals]
            resource_rows.append({
                "scene": label,
                "scene_key": scene,
                "method": method,
                "seeds": len(evals),
                "lb": _stats(lb_vals),
                "excess_pct": _stats(exc_vals),
                "peak_prbs": _stats(peak_vals),
                "total_prbs": _stats(tot_vals),
                "joint_pct": _stats(joint_vals),
            })
            budgets = evals[0].get("budgets", [])
            for b in budgets:
                bkey = str(b)
                if not all(bkey in e.get("by_budget", {}) for e in evals):
                    continue
                service_rows.append({
                    "scene": label,
                    "scene_key": scene,
                    "budget": int(b),
                    "method": method,
                    "allocated_prbs": _stats([e["by_budget"][bkey]["allocated_prbs"] for e in evals]),
                    "shortfall_prbs": _stats([e["by_budget"][bkey]["shortfall_prbs"] for e in evals]),
                    "throughput_mbps": _stats([e["by_budget"][bkey]["throughput_mbps"] for e in evals]),
                    "unmet_mbps": _stats([e["by_budget"][bkey]["unmet_mbps"] for e in evals]),
                    "overload_cell_frac": _stats([e["by_budget"][bkey]["overload_cell_frac"] for e in evals]),
                })
                if method == "link_mvd_h5":
                    fairness_rows.append({
                        "scene": label,
                        "scene_key": scene,
                        "budget": int(b),
                        "method": method,
                        "bottom20_delta_kbps": _stats([e["by_budget"][bkey]["bottom20_delta_kbps"] for e in evals]),
                        "middle60_delta_kbps": _stats([e["by_budget"][bkey]["middle60_delta_kbps"] for e in evals]),
                        "top20_delta_kbps": _stats([e["by_budget"][bkey]["top20_delta_kbps"] for e in evals]),
                        "delta_jain_x100": _stats([e["by_budget"][bkey]["delta_jain"] * 100.0 for e in evals]),
                        "delta_throughput_mbps": _stats([e["by_budget"][bkey]["delta_throughput_mbps"] for e in evals]),
                    })
    payload = {
        "schema_version": 2,
        "seeds": list(SEEDS),
        "ci_level": 0.95,
        "resource_demand": resource_rows,
        "service": service_rows,
        "fairness": fairness_rows,
    }
    write_json(lc_root / "summary.json", payload)
    return payload


def _summarize_heterogeneous_demand(root, scenes_map):
    het_root = root / "heterogeneous_demand"
    if not het_root.is_dir():
        return None
    demand_rows = []
    allocation_rows = []
    for scene in SCENE_ORDER:
        label = scenes_map[scene]
        alloc_methods = ("static_cio", HET_BEST_BASELINE[scene], "link_mvd_h5")
        for method in HET_METHODS:
            evals = []
            for seed in SEEDS:
                path = het_root / scene / method / ("seed_%d" % seed) / "evaluation.json"
                if path.is_file():
                    evals.append(read_json(path))
            if not evals:
                continue
            demand_rows.append({
                "scene": label,
                "scene_key": scene,
                "method": method,
                "seeds": len(evals),
                "profiles": {p: _stats([e["lb"][p] for e in evals]) for p in HET_PROFILES},
            })
            if method in alloc_methods:
                for rule in HET_ALLOC_RULES:
                    if not all(rule in e.get("unmet_mbps", {}) for e in evals):
                        continue
                    allocation_rows.append({
                        "scene": label,
                        "scene_key": scene,
                        "method": method,
                        "allocation": rule,
                        "critical_budget": int(evals[0].get("critical_budget", 50)),
                        "seeds": len(evals),
                        "profiles": {p: _stats([e["unmet_mbps"][rule][p] for e in evals]) for p in HET_PROFILES},
                    })
    payload = {
        "schema_version": 1,
        "seeds": list(SEEDS),
        "ci_level": 0.95,
        "demand_profiles": demand_rows,
        "allocation_rules": allocation_rows,
    }
    write_json(het_root / "summary.json", payload)
    return payload


def _rebuild_figure_data(runs, write_path):
    from pic.plot_chapter5_figures import (
        CONVERGENCE_METHODS, HISTORY_FAMILIES, HISTORY_LENGTHS, SCENES, STEPS,
        rendering_settings, summarize as fig_summarize, validate_public_data,
    )

    families = {
        "SAC": "sac",
        "SAC+MVD": "sac_mvd",
        "Link": "link",
        "Link+MVD": "link_mvd",
        "Transformer SAC": "transformer_sac",
        "CQL": "cql",
        "IQL": "iql",
    }
    # Check whether all 60 5-seed figure runs exist before rebuilding.
    needed = set()
    for scene in SCENES:
        for seed in SEEDS:
            for family in HISTORY_FAMILIES:
                for h in HISTORY_LENGTHS:
                    needed.add((scene, families[family], h, seed))
            for _, family, h in CONVERGENCE_METHODS:
                needed.add((scene, families[family], h, seed))
    if not needed.issubset(runs):
        return False

    data = dict(
        schema_version=3,
        seeds=list(SEEDS),
        metric="100 * mean_load_std",
        display_scale=100,
        sd_ddof=1,
        scenes=list(SCENES.values()),
        checkpoint_selection="minimum_train_mean_load_std_then_earliest_step",
        protocol=dict(
            training_environments=10,
            test_environments=10,
            random_trajectories_per_training_environment=64,
            rsrp_normalization="train_zscore",
            map_reward_scale=10,
            measurement_driven_reward_scale=1,
            evaluation_reward_scale=1,
            critic_updates=30000,
            actor_updates=15000,
        ),
        rendering=rendering_settings(),
        history=[],
        convergence=[],
        uncertainty="Two-sided pointwise 95% Student t CI for the mean",
    )
    for scene, label in SCENES.items():
        for family in HISTORY_FAMILIES:
            values, selected_steps = [], []
            for seed in SEEDS:
                seed_runs = [runs[(scene, families[family], h, seed)] for h in HISTORY_LENGTHS]
                values.append([r["selected"]["test_mean_load_std"] * 100.0 for r in seed_runs])
                selected_steps.append([r["selected"]["step"] for r in seed_runs])
            mean, sd, ci95 = fig_summarize(values)
            data["history"].append(dict(
                scene=label,
                method=family,
                history_lengths=list(HISTORY_LENGTHS),
                seed_test=values,
                selected_steps=selected_steps,
                mean=mean,
                sd=sd,
                ci95_half_width=ci95,
            ))
        for method, family, h in CONVERGENCE_METHODS:
            train, test = [], []
            for seed in SEEDS:
                records = runs[(scene, families[family], h, seed)]["checkpoints"]
                if [r["step"] for r in records] != STEPS:
                    raise ValueError("Unexpected checkpoint steps for %s %s seed %d" % (scene, method, seed))
                train.append([r["train_mean_load_std"] * 100.0 for r in records])
                test.append([r["test_mean_load_std"] * 100.0 for r in records])
            mean, sd, ci95 = fig_summarize(train)
            test_mean, test_sd, test_ci95 = fig_summarize(test)
            data["convergence"].append(dict(
                scene=label,
                method=method,
                steps=STEPS,
                seed_train=train,
                mean=mean,
                sd=sd,
                seed_test=test,
                test_mean=test_mean,
                test_sd=test_sd,
                ci95_half_width=ci95,
                test_ci95_half_width=test_ci95,
            ))
    validate_public_data(data, "all")
    write_json(write_path, data)
    return True


def summarize(root, skip_figure_data=False):
    from pic.plot_chapter5_figures import SCENES

    root = Path(root)
    groups = defaultdict(list)
    runs = {}
    manifest = []

    for sub in PUBLIC_RUN_ROOTS:
        subdir = root / sub
        if not subdir.is_dir():
            continue
        for path in sorted(subdir.rglob("checkpoint_summary.json")):
            summary = read_json(path)
            if summary.get("scene") not in SCENE_ORDER:
                continue
            components = path.relative_to(root).parts
            group = "/".join(components[:components.index(summary["scene"])])
            key = (group, summary["scene"], summary["method"], summary["history_length"], summary["rollouts"])
            groups[key].append(summary["selected"]["test_mean_load_std"] * 100.0)
            manifest.append(dict(
                group=group,
                scene=summary["scene"],
                method=summary["method"],
                history_length=summary["history_length"],
                rollouts=summary["rollouts"],
                seed=summary["seed"],
                selected_step=summary["selected"]["step"],
                path=path.parent.relative_to(root).as_posix(),
            ))
            if group in ("main", "history"):
                runs[(summary["scene"], summary["method"], summary["history_length"], summary["seed"])] = summary

    for scene in SCENE_ORDER:
        rules_dir = root / "main" / scene / "rules"
        if not rules_dir.is_dir():
            continue
        for path in sorted(rules_dir.glob("seed_*/test/*.json")):
            result = read_json(path)
            if "policy" not in result:
                continue
            groups[("main", scene, result["policy"], 0, 0)].append(result["mean_load_std"] * 100.0)

    rows = []
    for (g, s, m, h, c), vals in sorted(groups.items()):
        st = _stats(vals)
        rows.append(dict(
            group=g,
            scene=s,
            method=m,
            history_length=h,
            rollouts=c,
            seeds=st["seeds"],
            mean=st["mean"],
            sd=st["sd"],
            ci95=st["ci95"],
        ))

    write_json(root / "summary.json", dict(
        schema_version=2,
        display_scale=100,
        sd_ddof=1,
        ci_level=0.95,
        seeds=list(SEEDS),
        results=rows,
    ))
    write_json(root / "release_manifest.json", dict(
        format="public_results_v2",
        seeds=list(SEEDS),
        runs=manifest,
    ))

    lines = [
        "# Public Simulation Results Summary",
        "",
        "All load-balance (LB) entries report `100 × mean_load_std` as five-seed `Mean ± 95% CI` (two-sided Student's $t$ interval, $df=4$).",
        "",
        "## Main, Ablation, History, Rollout-Count, and PM-Gain Runs",
        "",
        "| Group | Scene | Method | H | Rollouts | Seeds | Mean ± 95% CI |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        det = r["method"] in ("static_cio", "recorded_association")
        lines.append(
            "| {group} | {scene} | {method} | {history_length} | {rollouts} | {seeds} | {val} |".format(
                val=_fmt(r, deterministic=det), **r
            )
        )

    lc_summary = _summarize_load_concentration(root, SCENES)
    if lc_summary and lc_summary["resource_demand"]:
        lines.extend([
            "",
            "## Resource Demand and Load Concentration (Table VIII)",
            "",
            "| Scene | Policy | LB | Excess (%) | Peak (PRBs) | Total (PRBs) |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in lc_summary["resource_demand"]:
            det = row["method"] == "static_cio"
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                row["scene"], row["method"],
                _fmt(row["lb"], det), _fmt(row["excess_pct"], det),
                _fmt(row["peak_prbs"], det), _fmt(row["total_prbs"], det),
            ))

    het_summary = _summarize_heterogeneous_demand(root, SCENES)
    if het_summary and het_summary["demand_profiles"]:
        lines.extend([
            "",
            "## Heterogeneous Traffic Demand (Table IX)",
            "",
            "| Scene | Method | Fixed | Mild | High variance | Spatial skew |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in het_summary["demand_profiles"]:
            det = row["method"] == "static_cio"
            p = row["profiles"]
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                row["scene"], row["method"],
                _fmt(p["fixed"], det), _fmt(p["het_mild"], det),
                _fmt(p["het_high_var"], det), _fmt(p["het_spatial_skew"], det),
            ))

    if (root / "association_changes").is_dir():
        from eval_association_changes import summarize_association_changes
        summarize_association_changes(root / "association_changes")

    diag_summary_path = root / "diagnostics" / "summary.json"
    if diag_summary_path.is_file():
        lines.extend([
            "",
            "## Additional Response Diagnostics",
            "",
            "See `results/diagnostics/summary.json` for Site B `TP Gain`, Site B heterogeneous-demand retraining, and `Recorded Association` vs `Fixed CIO` agreement diagnostics.",
        ])

    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not skip_figure_data:
        _rebuild_figure_data(runs, ROOT / "pic/chapter5_figure_data.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--skip-figure-data", action="store_true")
    args = parser.parse_args()
    summarize(args.results_root, skip_figure_data=args.skip_figure_data)

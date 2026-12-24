"""Shared command-line handling for the separate paper-method entry points."""
import argparse
import math
from pathlib import Path
import re
import shutil

import torch

from agent.attention_data import add_rsrp_normalization_args
from agent.history_fusion_link_sac import PROJECTED_MEAN_REPRESENTATION
from agent.user_attention_link_sac import ATTENTION_ONLY_REPRESENTATION, REPRESENTATION
from utils.experiment_utils import (
    add_actor_update_args, add_common_train_args, collect_targets, evaluate_model,
    read_json, set_cpu_threads, sha256, write_json,
)

LINK_POOLING_REPRESENTATIONS = {
    "mean_attention": REPRESENTATION,
    "mean": PROJECTED_MEAN_REPRESENTATION,
    "attention": ATTENTION_ONLY_REPRESENTATION,
}


def training_args(method, argv=None):
    parser = argparse.ArgumentParser(description="Train %s from offline data." % method)
    add_common_train_args(parser)
    add_actor_update_args(parser)
    add_rsrp_normalization_args(parser)
    parser.set_defaults(train_steps=30000, checkpoint_interval=2000,
                        actor_update_interval=2, rsrp_normalization="train_zscore", cpu_threads=2)
    link = method.startswith("link")
    parser.add_argument("--history-length", type=int, default=5 if link else 1)
    parser.add_argument("--sampling", choices=("shuffled", "matched"), default="matched" if method.endswith("mvd") else "shuffled")
    parser.add_argument("--link-pooling", choices=tuple(LINK_POOLING_REPRESENTATIONS), default="mean_attention",
                        help="Directed-link user aggregation variant (Table VI)")
    parser.add_argument("--differential-pairing", choices=("none", "matched", "random", "cross_group"), default=None,
                        help="Transition pairing for differential TD loss (Table VI)")
    parser.add_argument("--reward-objective", choices=("lb", "pm_gain", "tp_gain"), default="lb",
                        help="Training reward objective (LB, PM Gain Eq. 31, or diagnostic TP Gain)")
    parser.add_argument("--tp-budget", type=int, default=None,
                        help="Per-cell PRB budget B required when --reward-objective tp_gain")
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128 if link else 256)
    parser.add_argument("--summary-dim", type=int, default=32)
    parser.add_argument("--temporal-dim", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.differential_pairing is None:
        args.differential_pairing = "matched" if method.endswith("mvd") else "none"
    if args.differential_pairing == "matched" and args.sampling != "matched":
        parser.error("Matched value-difference training requires --sampling matched")
    if args.differential_pairing == "cross_group":
        args.sampling = "matched"
    elif args.differential_pairing == "random":
        args.sampling = "shuffled"
    if args.reward_objective == "tp_gain" and (args.tp_budget is None or args.tp_budget < 1):
        parser.error("--reward-objective tp_gain requires a positive --tp-budget")
    args.differential_weight = 1.0 if args.differential_pairing != "none" else 0.0
    args.representation = (
        LINK_POOLING_REPRESENTATIONS[args.link_pooling] if link
        else "attention_sac" if args.history_length == 1 else "history_attention_sac"
    )
    args.shared_target_noise = args.detach_differential_encoder = False
    return args


def train_method(method, argv=None):
    args = training_args(method, argv)
    output = Path(args.output_dir)
    if any(output.glob("*.pt")) or (output / "training_metrics.jsonl").exists():
        raise ValueError("Training already exists; choose a new output directory")
    # Retain each original training path and its RNG/update ordering.
    if method == "sac" and args.sampling == "shuffled":
        if args.history_length == 1:
            from utils.train_current import train
            return train(args)
        from utils.train_history import train
        return train(args, differential=False)
    from utils.train_matched import train
    return train(args, use_matched=args.sampling == "matched")


METHOD_TYPES = {
    "sac": ("attention_sac", "history_attention_sac"),
    "sac_mvd": ("attention_sac", "history_attention_sac", "matched_differential_history_sac"),
    "link": (REPRESENTATION, PROJECTED_MEAN_REPRESENTATION, ATTENTION_ONLY_REPRESENTATION),
    "link_mvd": (REPRESENTATION, PROJECTED_MEAN_REPRESENTATION, ATTENTION_ONLY_REPRESENTATION),
    "cql": ("cql", "history_cql"), "iql": ("iql", "history_iql"),
    "transformer_sac": ("transformer_sac",),
}


def _resolve_tp_budget(metadata):
    budget = metadata.get("tp_budget")
    if budget is None and isinstance(metadata.get("reward_relabel"), dict):
        budget = metadata["reward_relabel"].get("tp_budget")
    return int(budget) if budget is not None else None


def _canonical_method_name(method, metadata):
    objective = metadata.get("reward_objective", "lb")
    if objective == "pm_gain":
        return "pm_gain"
    if objective == "tp_gain":
        budget = _resolve_tp_budget(metadata)
        return "tp_gain_%d" % budget if budget is not None else "tp_gain"
    pairing = metadata.get("differential_pairing")
    if method.startswith("link") and pairing == "random":
        return "link_random_pair"
    if method.startswith("link") and pairing == "cross_group":
        return "link_cross_group"
    model_type = metadata.get("model_type")
    if model_type == PROJECTED_MEAN_REPRESENTATION:
        return "link_mean_mvd" if method.endswith("mvd") else "link_mean"
    if model_type == ATTENTION_ONLY_REPRESENTATION:
        return "link_attention_mvd" if method.endswith("mvd") else "link_attention"
    return method


def summarize_run(directory, method, seed):
    """Select by training scores and retain a portable selected checkpoint."""
    directory = Path(directory)
    previous_path = directory / "checkpoint_summary.json"
    previous = read_json(previous_path) if previous_path.exists() else {}
    metadata_path = directory / "training_complete.json"
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    objective = metadata.get("reward_objective", previous.get("reward_objective", "lb"))
    records = []
    for path in sorted((directory / "evaluations").glob("step_*_train.json")):
        step = int(path.name.split("_")[1])
        train = read_json(path)
        test = read_json(path.with_name("step_%d_test.json" % step))
        if train["seed"] != seed or test["seed"] != seed:
            raise ValueError("Evaluation seed does not match the run")
        row = dict(step=step, train_mean_load_std=train["mean_load_std"],
                   test_mean_load_std=test["mean_load_std"])
        if "mean_peak_mean_gain" in train and "mean_peak_mean_gain" in test:
            row["train_peak_mean_gain"] = train["mean_peak_mean_gain"]
            row["test_peak_mean_gain"] = test["mean_peak_mean_gain"]
        if "mean_tp_gain_mbps" in train and "mean_tp_gain_mbps" in test:
            row["train_tp_gain_mbps"] = train["mean_tp_gain_mbps"]
            row["test_tp_gain_mbps"] = test["mean_tp_gain_mbps"]
        records.append(row)
    records.sort(key=lambda row: row["step"])
    if not records or any(not math.isfinite(row[key]) for row in records
                          for key in ("train_mean_load_std", "test_mean_load_std")):
        raise ValueError("Missing or non-finite checkpoint evaluations")
    if metadata.get("saved_steps") and [row["step"] for row in records] != metadata["saved_steps"]:
        raise ValueError("Evaluations do not cover the saved checkpoint steps")
    if objective == "pm_gain" and all("train_peak_mean_gain" in r for r in records):
        selected = max(records, key=lambda row: (row["train_peak_mean_gain"], -row["step"]))
        selection_metric = "max_train_peak_mean_gain"
    elif objective == "tp_gain" and all("train_tp_gain_mbps" in r for r in records):
        selected = max(records, key=lambda row: (row["train_tp_gain_mbps"], -row["step"]))
        selection_metric = "max_train_tp_gain_mbps"
    else:
        selected = min(records, key=lambda row: (row["train_mean_load_std"], row["step"]))
        selection_metric = "min_train_mean_load_std"
    from utils.experiment_utils import checkpoint_name
    source = directory / checkpoint_name(selected["step"], metadata.get("train_steps", records[-1]["step"]))
    destination = directory / "selected.pt"
    if source.exists():
        temporary = directory / "selected.pt.tmp"
        shutil.copyfile(str(source), str(temporary))
        temporary.replace(destination)
    elif not destination.exists() or previous.get("selected", {}).get("step") != selected["step"]:
        raise ValueError("The checkpoint selected by training scores is unavailable")
    scene = next((part for part in reversed(directory.parts)
                  if part in ("map", "site_a", "site_b", "site_c")), None)
    history = re.search(r"_h(\d+)(?:_|$)", directory.parent.name)
    rollouts = re.search(r"rollouts_(\d+)", str(directory) + "/" + metadata.get("dataset", ""))
    resolved_method = _canonical_method_name(method, metadata) if metadata else previous.get("method", method)
    summary = dict(scene=scene, method=resolved_method, seed=seed,
                   history_length=int(history.group(1)) if history else metadata.get("model_config", {}).get("history_length", previous.get("history_length", 1)),
                   rollouts=int(rollouts.group(1)) if rollouts else previous.get("rollouts", 64),
                   checkpoints=records, selected=selected, selected_checkpoint="selected.pt",
                   selection_metric=selection_metric, model_sha256=sha256(destination))
    if objective != "lb":
        summary["reward_objective"] = objective
        resolved_budget = _resolve_tp_budget(metadata)
        if resolved_budget is not None:
            summary["tp_budget"] = resolved_budget
    write_json(previous_path, summary)
    return summary


def evaluate_method(method, argv=None):
    parser = argparse.ArgumentParser(description="Evaluate %s and select checkpoints on training environments." % method)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--run-dir", help="Evaluate every saved checkpoint, then select by training score")
    parser.add_argument("--env-list", help="Environment list for a single checkpoint")
    parser.add_argument("--train-env-list")
    parser.add_argument("--test-env-list")
    parser.add_argument("--output", help="JSON output for a single checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--summarize-only", action="store_true",
                        help="Rebuild selection metadata from saved evaluations without replaying models")
    args = parser.parse_args(argv)
    if args.max_steps < 0:
        parser.error("max-steps must be nonnegative")
    if args.summarize_only:
        if not args.run_dir:
            parser.error("--summarize-only requires --run-dir")
        summary = summarize_run(args.run_dir, method, args.seed)
        print("mean_load_std=%.6f" % summary["selected"]["test_mean_load_std"], flush=True)
        return summary
    set_cpu_threads(args.cpu_threads)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def score(path, env_list, output, gain_objective=None, tp_budget=None):
        targets = collect_targets(argparse.Namespace(env=None, env_list=env_list))
        result = evaluate_model(
            path, targets, device, args.seed, args.max_steps, METHOD_TYPES[method],
            gain_objective=gain_objective, tp_budget=tp_budget,
        )
        write_json(output, result)
        return result["mean_load_std"]

    if args.checkpoint:
        if not args.env_list or not args.output:
            parser.error("--checkpoint requires --env-list and --output")
        value = score(Path(args.checkpoint), args.env_list, args.output)
    else:
        if not args.train_env_list or not args.test_env_list:
            parser.error("--run-dir requires --train-env-list and --test-env-list")
        directory = Path(args.run_dir)
        metadata = read_json(directory / "training_complete.json")
        gain_objective = metadata.get("reward_objective", "lb")
        tp_budget = _resolve_tp_budget(metadata)
        from utils.experiment_utils import checkpoint_name
        for step in metadata["saved_steps"]:
            path = directory / checkpoint_name(step, metadata["train_steps"])
            score(path, args.train_env_list, directory / "evaluations" / ("step_%d_train.json" % step),
                  gain_objective=gain_objective, tp_budget=tp_budget)
            score(path, args.test_env_list, directory / "evaluations" / ("step_%d_test.json" % step),
                  gain_objective=gain_objective, tp_budget=tp_budget)
        summary = summarize_run(directory, method, args.seed)
        value = summary["selected"]["test_mean_load_std"]
    print("mean_load_std=%.6f" % value, flush=True)

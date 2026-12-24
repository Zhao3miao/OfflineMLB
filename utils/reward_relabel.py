"""In-memory offline reward relabeling for PM Gain, TP Gain, and heterogeneous demand."""
import numpy as np

DEMAND_BPS = 1_024_000.0
RATES_PER_PRB = np.arange(1, 11, dtype=np.float64) * 90_000.0
PRBS_PER_MCS = np.ceil(DEMAND_BPS / RATES_PER_PRB)
B_REF = 50.0


def _counts_from_tokens(tokens):
    """Compute (serving_counts, strongest_rsrp_counts) of shape (N, 3, 10)."""
    n = len(tokens)
    serving = np.zeros((n, 3, 10), dtype=np.float64)
    reference = np.zeros((n, 3, 10), dtype=np.float64)
    for idx, frame in enumerate(tokens):
        arr = np.asarray(frame, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 9 or len(arr) == 0:
            raise ValueError("Invalid next_user_obs at transition %d" % idx)
        mask, assoc = arr[:, 3:6], arr[:, 6:9]
        if not np.all(assoc.sum(axis=1) == 1.0):
            raise ValueError("Invalid one-hot association at transition %d" % idx)
        signals = np.where(mask == 1.0, arr[:, :3], -np.inf)
        rows = np.arange(len(arr))
        cell = assoc.argmax(axis=1)
        rsrp = signals[rows, cell]
        if not np.all(np.isfinite(rsrp)):
            raise ValueError("Unmeasured serving cell at transition %d" % idx)
        mcs = np.clip(9.0 * (rsrp + 110.0) / 45.0, 0.0, 9.0).astype(np.int64)
        serving[idx] = np.bincount(cell * 10 + mcs, minlength=30).reshape(3, 10)
        best = signals.argmax(axis=1)
        best_mcs = np.clip(9.0 * (signals[rows, best] + 110.0) / 45.0, 0.0, 9.0).astype(np.int64)
        reference[idx] = np.bincount(best * 10 + best_mcs, minlength=30).reshape(3, 10)
    return serving, reference


def peak_mean_load(counts):
    """Reference-normalized peak plus mean cell load: (max Q_j + mean Q_j) / B_ref."""
    loads = (np.asarray(counts, dtype=np.float64) @ PRBS_PER_MCS) / B_REF
    return np.max(loads, axis=-1) + np.mean(loads, axis=-1)


def throughput_mbps(counts, budget):
    """Aggregate modeled throughput (Mbit/s) under proportional PRB allocation."""
    counts = np.asarray(counts, dtype=np.float64)
    req = counts @ PRBS_PER_MCS
    scale = np.minimum(1.0, float(budget) / np.maximum(req, 1.0))
    rates = np.minimum(DEMAND_BPS, PRBS_PER_MCS[None, :] * scale[..., None] * RATES_PER_PRB[None, :])
    return np.sum(counts * rates, axis=(-2, -1)) / 1e6


def _matched_groups(arrays):
    buckets = {}
    for idx, (scene, step) in enumerate(zip(arrays["scenario_id"], arrays["time_step"])):
        buckets.setdefault((str(scene), int(step)), []).append(idx)
    sizes = {len(v) for v in buckets.values()}
    if len(sizes) != 1:
        raise ValueError("Expected uniform matched group sizes, got %s" % sorted(sizes))
    return np.asarray([buckets[k] for k in sorted(buckets)], dtype=np.int64)


def relabel_rewards(arrays, objective, tp_budget=None, lb_reference_scale=1.0):
    """Return (relabeled_arrays, stats) without mutating stored offline files.

    Objectives:
      - pm_gain: peak-plus-mean gain relative to strongest-RSRP association (Eq. 31),
        variance-matched to the original LB reward within matched snapshot groups.
      - tp_gain: throughput gain (Mbit/s) at per-cell capacity `tp_budget` relative to
        strongest-RSRP association, variance-matched to the LB reward.
    """
    if objective not in ("pm_gain", "tp_gain"):
        raise ValueError("Unsupported relabel objective: %s" % objective)
    if objective == "tp_gain" and (tp_budget is None or int(tp_budget) < 1):
        raise ValueError("tp_gain requires a positive --tp-budget")
    serving, reference = _counts_from_tokens(arrays["next_user_obs"])
    groups = _matched_groups(arrays)
    if objective == "pm_gain":
        raw = peak_mean_load(reference) - peak_mean_load(serving)
    else:
        raw = throughput_mbps(serving, int(tp_budget)) - throughput_mbps(reference, int(tp_budget))
    lb = np.asarray(arrays["reward"], dtype=np.float64) * float(lb_reference_scale)
    lb_var = float(np.mean(np.var(lb[groups], axis=1)))
    raw_var = float(np.mean(np.var(raw[groups], axis=1)))
    if raw_var <= 0.0:
        raise ValueError("Relabeled reward has zero within-snapshot variance")
    scale = float(np.sqrt(lb_var / raw_var))
    updated = dict(arrays)
    updated["reward"] = (raw * scale).astype(np.float32)
    stats = dict(
        objective=objective,
        tp_budget=int(tp_budget) if tp_budget is not None else None,
        lb_within_snapshot_std=float(np.sqrt(lb_var)),
        raw_within_snapshot_std=float(np.sqrt(raw_var)),
        matched_reward_scale=scale,
        raw_mean=float(raw.mean()),
        scaled_mean=float(updated["reward"].mean()),
    )
    return updated, stats

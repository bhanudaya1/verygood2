"""Step 5: reactive vs forecast-driven scaling on the held-out test set. Run train.py first.
Single-seed table and figure first, then five seeds with and without bursts.

For each VM-hour: capacity for hour t+1 = estimate made at hour t + safety buffer.
Reactive uses the current CPU as its estimate; predictive uses a model forecast.
A violation is an hour where demand exceeds capacity. Idle is unused capacity.
All values are in CPU percentage points of one VM.

ponytail: continuous capacity, always ready one hour later; no instance sizes, cooldowns,
prices or latency model. Add those before making any cost or real SLA claim.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FEATURES, TARGET, add_features, generate, split
from train import NAIVE, OUT, SEEDS, models

POLICIES = {"Reactive": NAIVE, "Predictive (Gradient Boosting)": "Gradient Boosting",
            "Predictive (ANN)": "ANN (MLP)"}


def simulate(demand, estimate, buffer):
    gap = estimate + buffer - demand
    return {"violation_%": 100 * np.mean(gap < 0),
            "idle_pts": np.mean(np.maximum(gap, 0)),
            "shortfall_pts": np.mean(np.maximum(-gap, 0))}


def buffer_for(demand, estimate, violation_pct):
    """Smallest buffer that holds violations to the target.
    It is read off the test set, identically for every policy: a like-for-like comparison,
    not a buffer you could have known in advance.
    """
    return np.quantile(demand - estimate, 1 - violation_pct / 100, method="higher")


def planned_ahead(seed, burst_prob=0.01):
    """The harder test: choose each buffer from past data only, then apply it to the test period.
    The last 20% of the training period calibrates: a model fitted on the earlier 80% gives the
    errors, and the buffer is their quantile. The forecast is then refitted on all training data.
    """
    train, test = split(add_features(generate(seed, burst_prob=burst_prob)))
    fit, calib = split(train)
    rows = []
    for policy, name in POLICIES.items():
        if name == NAIVE:
            calib_est, test_est = calib.cpu_util_pct, test.cpu_util_pct
        else:
            calib_est = models(seed)[name].fit(fit[FEATURES], fit[TARGET]).predict(calib[FEATURES])
            test_est = models(seed)[name].fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])
        for target in (10, 5, 1):
            planned = buffer_for(calib[TARGET].to_numpy(), np.asarray(calib_est), target)
            matched = buffer_for(test[TARGET].to_numpy(), np.asarray(test_est), target)
            for mode, b in (("planned", planned), ("matched", matched)):
                rows.append({"seed": seed, "bursts": burst_prob > 0, "policy": policy, "mode": mode,
                             "target_%": target, "buffer_pts": b,
                             **simulate(test[TARGET].to_numpy(), np.asarray(test_est), b)})
    return rows


def across_seeds():
    runs = pd.DataFrame([r for burst in (0.01, 0.0) for s in SEEDS for r in planned_ahead(s, burst)])
    runs.round(4).to_csv(OUT / "autoscaling_by_seed.csv", index=False)
    summary = runs.groupby(["bursts", "mode", "target_%", "policy"])[["violation_%", "idle_pts"]].mean()
    summary.round(3).to_csv(OUT / "autoscaling_seed_summary.csv")
    print(summary.round(3).to_string())
    idle = runs[runs["mode"] == "matched"].pivot_table(
        index=["bursts", "target_%", "seed"], columns="policy", values="idle_pts")
    wins = idle.lt(idle["Reactive"], axis=0).drop(columns="Reactive").groupby(level=[0, 1]).sum()
    print("\nSeeds (of 5) where forecasting leaves less idle capacity than reactive:\n", wins.to_string())


def main():
    p = pd.read_csv(OUT / "predictions.csv")
    demand = p[TARGET].to_numpy()
    rows = []
    for policy, col in POLICIES.items():
        est = p[col].to_numpy()
        rows.append({"policy": policy, "comparison": "same 10-point buffer", "buffer_pts": 10.0,
                     **simulate(demand, est, 10.0)})
        for target in (10, 5, 1):
            b = buffer_for(demand, est, target)
            rows.append({"policy": policy, "comparison": f"{target}% violations", "buffer_pts": b,
                         **simulate(demand, est, b)})
    table = pd.DataFrame(rows).sort_values("comparison", kind="stable").round(3)
    table.to_csv(OUT / "autoscaling.csv", index=False)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for policy, col in POLICIES.items():
        curve = pd.DataFrame([simulate(demand, p[col].to_numpy(), b) for b in np.linspace(0, 30, 121)])
        ax.plot(curve["violation_%"], curve["idle_pts"], label=policy)
    ax.set(xlim=(0, 20), xlabel="Violation rate (% of VM-hours)", ylabel="Mean idle capacity (CPU points)",
           title="Autoscaling trade-off (lower and further left is better)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_autoscaling_tradeoff.png", dpi=150)


if __name__ == "__main__":
    assert simulate(np.array([50, 70]), np.array([55, 55]), 5) == {
        "violation_%": 50.0, "idle_pts": 5.0, "shortfall_pts": 5.0}
    main()
    across_seeds()

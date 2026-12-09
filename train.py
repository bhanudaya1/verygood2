"""Steps 3-4: train and score the models, then write tables and figures to results/."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from data import FEATURES, TARGET, add_features, generate, split

OUT = Path(__file__).parent / "results"
SEEDS = [42, 1, 2, 3, 4]  # each seed regenerates the data and re-initialises the models
NAIVE = "Naive (next = current)"


def models(seed):
    # The report gives no Decision Tree depth or MLP learning settings: depth 10 and sklearn defaults are ours.
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=seed),
        "ANN (MLP)": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=seed)),
    }


def score(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p),
            "R2": r2_score(y, p), "MAPE_%": 100 * mean_absolute_percentage_error(y, p)}


def run(seed):
    raw = generate(seed)
    df = add_features(raw)
    train, test = split(df)
    preds = {NAIVE: test.cpu_util_pct.to_numpy()}
    rows = {NAIVE: {**score(test[TARGET], preds[NAIVE]), "train_s": 0.0}}
    fitted = {}
    for name, model in models(seed).items():
        start = time.perf_counter()
        model.fit(train[FEATURES], train[TARGET])
        elapsed = time.perf_counter() - start
        preds[name] = model.predict(test[FEATURES])
        rows[name] = {**score(test[TARGET], preds[name]), "train_s": elapsed}
        fitted[name] = model
    table = pd.DataFrame(rows).T.rename_axis("model")
    return raw, df, train, test, preds, table, fitted


def ablation(train, test):
    """Does active_tasks only matter because CPU at hour t was left out?"""
    sets = {
        "report's 17 (no current CPU)": [f for f in FEATURES if f != "cpu_util_pct"],
        "all 18": FEATURES,
        "18 without active_tasks": [f for f in FEATURES if f != "active_tasks"],
        "report's 17 without active_tasks": [f for f in FEATURES if f not in ("cpu_util_pct", "active_tasks")],
    }
    rows = {}
    for label, cols in sets.items():
        m = models(42)["Gradient Boosting"].fit(train[cols], train[TARGET])
        rows[label] = score(test[TARGET], m.predict(test[cols]))
    return pd.DataFrame(rows).T.rename_axis("feature_set")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def figures(raw, test, preds, table, forest, best):
    vm = raw[raw.vm_id == "vm_00"].head(14 * 24)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(vm.timestamp, vm.cpu_util_pct)
    ax.set(title="Observed CPU utilization, VM-00 (first 14 days)", ylabel="CPU (%)")
    fig.autofmt_xdate()
    save(fig, "fig1_cpu_example.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["RMSE", "R2"]):
        ax.barh(table.index, table[col])
        ax.set_title(f"Test {col}")
        ax.invert_yaxis()
    axes[1].set_yticklabels([])
    save(fig, "fig2_model_comparison.png")

    mask = (test.vm_id == "vm_00").to_numpy()
    when = test.timestamp[mask] + pd.Timedelta(hours=1)  # plot at the hour being predicted
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(when, test[TARGET][mask], color="black", label="Actual")
    ax.plot(when, preds[best][mask], "--", color="red", label=f"Predicted ({best})")
    ax.set(title="Actual vs predicted, VM-00 test period", ylabel="CPU (%)")
    ax.legend()
    fig.autofmt_xdate()
    save(fig, "fig3_actual_vs_predicted.png")

    importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance.index, importance)
    ax.set_title("Feature importance, Random Forest")
    save(fig, "fig4_feature_importance.png")
    importance[::-1].rename("importance").rename_axis("feature").to_csv(OUT / "feature_importance.csv")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(test[TARGET] - preds[best], bins=60)
    ax.set(title=f"Prediction error, {best}", xlabel="Actual - predicted (CPU points)", ylabel="Count")
    save(fig, "fig5_error_distribution.png")


def main():
    OUT.mkdir(exist_ok=True)
    runs = []
    for seed in SEEDS:
        raw, df, train, test, preds, table, fitted = run(seed)
        runs.append(table.assign(seed=seed))
        print(f"seed {seed} done", flush=True)
        if seed != SEEDS[0]:
            continue
        best = table.drop(NAIVE).RMSE.idxmin()
        raw.to_csv(OUT / "dataset.csv", index=False)
        table.round(4).to_csv(OUT / "metrics.csv")
        ablation(train, test).round(4).to_csv(OUT / "ablation.csv")
        test[["timestamp", "vm_id", TARGET]].assign(**preds).to_csv(OUT / "predictions.csv", index=False)
        figures(raw, test, preds, table, fitted["Random Forest"], best)
        print(f"rows: raw={len(raw)} usable={len(df)} train={len(train)} test={len(test)}; best={best}")

    every = pd.concat(runs).reset_index()
    every.round(4).to_csv(OUT / "metrics_by_seed.csv", index=False)
    summary = every.groupby("model")[["RMSE", "MAE", "R2", "MAPE_%"]].agg(["mean", "std"]).sort_values(("RMSE", "mean"))
    summary.round(4).to_csv(OUT / "metrics_seed_summary.csv")

    for name in ["metrics.csv", "ablation.csv", "feature_importance.csv", "metrics_seed_summary.csv"]:
        print(f"\n== {name}\n{(OUT / name).read_text()}")
    print("RMSE by seed\n", every.pivot(index="model", columns="seed", values="RMSE").round(3).to_string())


if __name__ == "__main__":
    main()

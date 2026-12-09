"""Presentation website. Run: .venv/bin/streamlit run app.py   (after train.py and autoscale.py)"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from autoscale import POLICIES, buffer_for, simulate
from data import TARGET
from train import NAIVE, OUT

# Validated categorical slots 1-3; colour follows the policy, never its rank.
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#191919"
POLICY_COLORS = alt.Scale(domain=list(POLICIES), range=[BLUE, ORANGE, AQUA])
HOUR = pd.Timedelta(hours=1)

st.set_page_config(page_title="Cloud Resource Demand Prediction", page_icon="☁️", layout="wide")


@st.cache_data
def load(name, dates=()):
    return pd.read_csv(OUT / name, parse_dates=list(dates))


def show(chart, height=340):
    st.altair_chart(chart.properties(height=height), width="stretch")


def table(df, **fmt):
    st.dataframe(df.style.format(fmt) if fmt else df, hide_index=True, width="stretch")


def bars(df, label, value, title, highlight=(), fmt=".3f"):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{value}:Q", title=title),
        tooltip=[f"{label}:N", alt.Tooltip(f"{value}:Q", format=fmt)])
    colour = alt.condition(alt.FieldOneOfPredicate(label, list(highlight)), alt.value(BLUE), alt.value(GREY)) \
        if highlight else alt.value(BLUE)
    return base.mark_bar(cornerRadiusEnd=4, size=18).encode(color=colour) \
        + base.mark_text(align="left", dx=5).encode(text=alt.Text(f"{value}:Q", format=fmt))


def lines(df, domain, colors, y_title="CPU (%)"):
    """df has columns time, value, series."""
    return alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("time:T", title=None),
        y=alt.Y("value:Q", title=y_title),
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=colors),
                        legend=alt.Legend(orient="top", title=None, labelLimit=300)),
        tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), "series:N", alt.Tooltip("value:Q", format=".1f")])


def planned_summary():
    runs = load("autoscaling_by_seed.csv")
    runs = runs[(runs["mode"] == "planned") & runs.bursts]
    s = runs.groupby(["target_%", "policy"], as_index=False)[["violation_%", "idle_pts"]].mean()
    base = s[s.policy == "Reactive"].set_index("target_%").idle_pts
    s["saving_%"] = 100 * (1 - s.idle_pts / s["target_%"].map(base))
    return s


def saving(summary, target, policy="Predictive (Gradient Boosting)"):
    return summary[(summary["target_%"] == target) & (summary.policy == policy)]["saving_%"].iloc[0]


# ---------------------------------------------------------------- pages
def overview():
    st.title("Machine Learning-Based Prediction of Cloud Resource Demand")
    st.markdown("**Forecasting next-hour VM CPU usage to support proactive resource allocation**  \n"
                "Anushka Singh · B.Tech CSE, 4th Year · JECRC University, Jaipur · 2026")
    m = load("metrics.csv").set_index("model")
    best = m.drop(NAIVE).RMSE.idxmin()
    c = st.columns(4)
    c[0].metric("Hourly records", "32,400", help="30 virtual machines over 45 days (synthetic)")
    c[1].metric(f"Best RMSE · {best}", f"{m.RMSE[best]:.2f}", help="Main run, seed 42. Lower is better.")
    c[2].metric("Lower error than baseline", f"{100 * (1 - m.RMSE[best] / m.RMSE[NAIVE]):.0f}%",
                help=f"Baseline: next hour = current hour (RMSE {m.RMSE[NAIVE]:.2f})")
    c[3].metric("Less idle capacity*", f"{saving(planned_summary(), 5):.0f}%",
                help="Gradient Boosting vs reactive scaling, 5% violation target, mean of five runs")
    st.caption("*In a simplified simulation on synthetic data, at the 5% violation target. "
               "The benefit is smaller at stricter targets; see Autoscaling.")

    left, right = st.columns(2)
    with left:
        st.subheader("The problem")
        st.markdown("""
Common autoscaling rules are **reactive**: they act after load has already changed.

- **Too little capacity:** requests slow down or fail while new capacity starts.
- **Too much capacity:** idle machines waste money and energy.

**Question:** can we forecast CPU one hour ahead accurately enough to allocate capacity *before* it is needed?
""")
    with right:
        st.subheader("Objectives")
        st.markdown("""
1. Build a time-stamped VM workload dataset.
2. Engineer time-series features without using future data.
3. Compare five ML models against a simple baseline.
4. Find which signals matter most.
5. Test forecast-based allocation in a simulation.
""")

    st.subheader("Pipeline")
    st.graphviz_chart("""
digraph { rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eaf2fc", color="#257de0", fontname="Helvetica"];
  edge [color="#666666"];
  "Synthetic telemetry" -> "Feature engineering" -> "Time-based\\n80/20 split" -> "5 models +\\nbaseline"
    -> "Evaluation" -> "Autoscaling\\nsimulation" }""", width="stretch")
    st.info("All data is **synthetic**. It imitates daily, weekly and burst patterns but has not been "
            "validated against real cloud traces.")


def dataset():
    st.title("Dataset")
    df = load("dataset.csv", ["timestamp"])
    st.markdown(f"**{len(df):,} rows · {df.vm_id.nunique()} VMs · {df.shape[1]} columns · hourly, "
                f"{df.timestamp.min():%d %b} to {df.timestamp.max():%d %b %Y}**")
    a, b, c = st.columns([1, 1, 2])
    vm = a.selectbox("Virtual machine", sorted(df.vm_id.unique()))
    metric = b.selectbox("Metric", ["cpu_util_pct", "mem_util_pct", "net_in_mbps", "net_out_mbps",
                                    "disk_io_mbps", "active_tasks"])
    first, last = df.timestamp.min().date(), df.timestamp.max().date()
    start, end = c.slider("Dates", first, last, (first, first + pd.Timedelta(days=13)), format="DD MMM")
    d = df[(df.vm_id == vm) & (df.timestamp >= pd.Timestamp(start)) & (df.timestamp < pd.Timestamp(end) + 24 * HOUR)]
    st.caption(f"{vm}: {d.vm_tier.iloc[0]} tier, {d.vcpu_allocated.iloc[0]} vCPU, "
               f"{d.mem_allocated_gb.iloc[0]:.0f} GB")
    show(lines(d.rename(columns={"timestamp": "time", metric: "value"})[["time", "value"]].assign(series=metric),
               [metric], [BLUE], metric))

    st.subheader("How the data is generated")
    st.code("CPU = (tier baseline + daily wave) x weekend factor + slow trend + correlated noise + rare bursts",
            language=None)
    st.markdown("Bursts add 15–35 points with 1% probability per hour. Memory, network, disk and active "
                "tasks are noisy functions of CPU. These constants are our own modelling choices.")
    st.subheader("Features given to the models")
    table(pd.DataFrame([
        ["Current and past CPU", "CPU at t, t-1, t-2, t-3"],
        ["Other lags", "memory and network-in at t-1"],
        ["Rolling statistics", "3 h and 6 h mean, 3 h standard deviation (past values only)"],
        ["Calendar", "hour of day, day of week, weekend flag"],
        ["Machine", "tier (3 flags), vCPU, memory"],
        ["Load", "active tasks"]], columns=["Group", "Features (18 in total)"]))
    st.markdown("**Target:** CPU one hour ahead. **Split:** first 80% of time for training, last 20% for "
                "testing, so the models are tested only on later data.")


def results():
    st.title("Model comparison")
    m = load("metrics.csv")
    names = {"RMSE": "RMSE", "MAE": "MAE", "R2": "R²", "MAPE_%": "MAPE %"}
    metric = st.radio("Metric", list(names), format_func=names.get, horizontal=True)
    st.caption("Higher is better." if metric == "R2" else "Lower is better.")
    ordered = m.sort_values(metric, ascending=metric != "R2")
    show(bars(ordered, "model", metric, names[metric], highlight=[ordered.model.iloc[0]]), 280)
    table(m.rename(columns={"R2": "R²", "MAPE_%": "MAPE %", "train_s": "Train time (s)"}),
          **{"MAE": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.4f}", "MAPE %": "{:.2f}", "Train time (s)": "{:.2f}"})
    st.caption("Main run (seed 42). Training times depend on the computer.")

    st.subheader("Is the result stable? Five independently generated datasets")
    s = load("metrics_by_seed.csv").groupby("model", as_index=False).agg(
        mean_rmse=("RMSE", "mean"), std_rmse=("RMSE", "std"), mean_r2=("R2", "mean")).sort_values("mean_rmse")
    table(s.rename(columns={"mean_rmse": "Mean RMSE", "std_rmse": "Std. dev.", "mean_r2": "Mean R²"}),
          **{"Mean RMSE": "{:.3f}", "Std. dev.": "{:.3f}", "Mean R²": "{:.4f}"})
    st.success("**Takeaway:** all five models beat the baseline. The ANN ranked first in all five runs, but "
               "its average lead over Gradient Boosting is under 1%, so the two are practically tied.")


def replay():
    st.title("Forecast replay")
    st.markdown("Step through the **test period** (data the models were not trained on). At each hour, the "
                "model forecasts the next hour.")
    p = load("predictions.csv", ["timestamp"])
    a, b = st.columns(2)
    vm = a.selectbox("Virtual machine", sorted(p.vm_id.unique()))
    model = b.selectbox("Model", [c for c in p.columns[3:] if c != NAIVE], index=4)
    d = p[p.vm_id == vm].reset_index(drop=True)
    i = st.slider("Hour in the test period", 0, len(d) - 1, 40)
    row, now = d.iloc[i], d.timestamp.iloc[i]
    reveal = st.toggle("Reveal what actually happened", value=False)

    c = st.columns(4)
    c[0].metric(f"CPU now ({now:%d %b %H:%M})", f"{row[NAIVE]:.1f}%")
    c[1].metric("Forecast for next hour", f"{row[model]:.1f}%", f"{row[model] - row[NAIVE]:+.1f} pts",
                delta_color="off")
    c[2].metric("Actual next hour", f"{row[TARGET]:.1f}%" if reveal else "hidden")
    c[3].metric("Forecast error", f"{abs(row[model] - row[TARGET]):.1f} pts" if reveal else "hidden")

    past = d.iloc[max(0, i - 47): i + 1]
    history = pd.DataFrame({"time": past.timestamp, "value": past[NAIVE], "series": "Actual CPU"})
    points = [("Forecast", row[model], ORANGE)] + ([("Actual next hour", row[TARGET], INK)] if reveal else [])
    dots = pd.DataFrame([{"time": now + HOUR, "value": v, "series": n} for n, v, _ in points])
    domain = ["Actual CPU"] + [n for n, _, _ in points]
    colors = [BLUE] + [c_ for _, _, c_ in points]
    show(lines(history, domain, colors) + lines(dots, domain, colors).mark_point(size=130, filled=True))

    st.subheader("Whole test period")
    whole = pd.concat([pd.DataFrame({"time": d.timestamp + HOUR, "value": d[col], "series": name})
                       for col, name in [(TARGET, "Actual"), (model, "Forecast")]])
    show(lines(whole, ["Actual", "Forecast"], [INK, ORANGE]).interactive(bind_y=False))
    st.caption("Drag to pan and scroll to zoom. Results are the saved seed 42 predictions.")


def features():
    st.title("What drives the forecast?")
    imp = load("feature_importance.csv")
    st.subheader("Random Forest feature importance")
    show(bars(imp.head(10), "feature", "importance", "Relative importance", highlight=["cpu_util_pct"]), 360)
    st.caption("Top 10 of 18. Importance shows what the model used, not cause and effect.")

    st.subheader("Experiment: is `active_tasks` really important?")
    ab = load("ablation.csv")
    ab["feature_set"] = ab.feature_set.map({
        "report's 17 (no current CPU)": "Without current CPU",
        "all 18": "All 18 features",
        "18 without active_tasks": "Without active_tasks",
        "report's 17 without active_tasks": "Without both"})
    show(bars(ab, "feature_set", "RMSE", "RMSE (lower is better)", highlight=["All 18 features"]), 220)
    st.success("**Finding:** when current CPU is available, removing `active_tasks` changes almost nothing. "
               "When current CPU is missing, `active_tasks` stands in for it. In this synthetic data it is "
               "generated from CPU. An earlier version of this analysis had left current CPU out.")


def autoscaling():
    st.title("Autoscaling simulation")
    st.markdown("**Capacity for the next hour = estimate + safety buffer.** *Reactive* uses current CPU as "
                "the estimate; *predictive* uses the forecast. A **violation** is an hour where demand is "
                "higher than capacity.")

    st.subheader("Main result: buffers chosen from past data only (mean of five runs)")
    s = planned_summary()
    c = st.columns(3)
    for col, target in zip(c, (10, 5, 1)):
        col.metric(f"{target}% violation target", f"{saving(s, target):.0f}% less idle",
                   help="Gradient Boosting compared with reactive scaling")
    ordered = s.assign(order=s.policy.map(list(POLICIES).index)) \
        .sort_values(["target_%", "order"], ascending=[False, True]).drop(columns="order")
    table(ordered.rename(columns={"target_%": "Target %", "policy": "Policy", "violation_%": "Achieved violations %",
                            "idle_pts": "Idle capacity (CPU pts)", "saving_%": "Idle saved vs reactive %"}),
          **{"Achieved violations %": "{:.2f}", "Idle capacity (CPU pts)": "{:.2f}",
             "Idle saved vs reactive %": "{:.1f}"})
    st.warning("**The 1% result is weak.** When violation rates are matched exactly, the saving at 1% is only "
               "about 4% for Gradient Boosting (8% for the ANN). Random bursts are hard to forecast. "
               "Achieved violation rates also end slightly above their targets.")

    st.subheader("Try it yourself (seed 42 test set)")
    p = load("predictions.csv", ["timestamp"])
    demand = p[TARGET].to_numpy()
    mode = st.radio("Compare using", ["The same safety buffer", "The same violation rate"], horizontal=True)
    if mode == "The same safety buffer":
        value = st.slider("Safety buffer (CPU points)", 0.0, 30.0, 10.0, 0.5)
        buffers = {k: value for k in POLICIES}
    else:
        value = st.slider("Violation rate (%)", 0.5, 20.0, 5.0, 0.5)
        buffers = {k: float(buffer_for(demand, p[col].to_numpy(), value)) for k, col in POLICIES.items()}
        st.caption("These buffers are read from the test data: fair for comparing, not known in advance.")
    sim = {k: simulate(demand, p[col].to_numpy(), buffers[k]) for k, col in POLICIES.items()}
    for col, (name, r) in zip(st.columns(3), sim.items()):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.metric("Violations", f"{r['violation_%']:.2f}%")
            st.metric("Idle capacity", f"{r['idle_pts']:.2f} pts")
            st.caption(f"Safety buffer: {buffers[name]:.1f} pts")

    a, b = st.columns(2)
    vm = a.selectbox("Virtual machine", sorted(p.vm_id.unique()))
    policy = b.selectbox("Policy to plot", list(POLICIES), index=1)
    d = p[p.vm_id == vm]
    plot = pd.concat([pd.DataFrame({"time": d.timestamp + HOUR, "value": v, "series": n}) for n, v in
                      [("Demand", d[TARGET]), ("Provisioned capacity", d[POLICIES[policy]] + buffers[policy])]])
    short = d[d[TARGET] > d[POLICIES[policy]] + buffers[policy]]
    marks = alt.Chart(pd.DataFrame({"time": short.timestamp + HOUR, "value": short[TARGET]})) \
        .mark_point(shape="cross", size=140, color="#ec4647", filled=True) \
        .encode(x="time:T", y="value:Q", tooltip=[alt.Tooltip("value:Q", title="Violation", format=".1f")])
    show((lines(plot, ["Demand", "Provisioned capacity"], [INK, BLUE]) + marks).interactive(bind_y=False))
    st.caption(f"Whole test period; scroll to zoom. Red crosses mark violations ({len(short)} for this VM).")

    st.subheader("Trade-off: violations vs idle capacity")
    curve = pd.DataFrame([{"policy": k, "buffer": float(x), **simulate(demand, p[col].to_numpy(), x)}
                          for k, col in POLICIES.items() for x in np.linspace(0, 30, 121)])
    show(alt.Chart(curve[curve["violation_%"] <= 20]).mark_line(strokeWidth=2).encode(
        x=alt.X("violation_%:Q", title="Violations (% of VM-hours)"),
        y=alt.Y("idle_pts:Q", title="Mean idle capacity (CPU points)"),
        color=alt.Color("policy:N", scale=POLICY_COLORS, legend=alt.Legend(orient="top", title=None, labelLimit=300)),
        order="buffer:Q",
        tooltip=["policy:N", alt.Tooltip("violation_%:Q", format=".2f"), alt.Tooltip("idle_pts:Q", format=".2f"),
                 alt.Tooltip("buffer:Q", format=".2f")]), 380)
    st.caption("Lower and further left is better.")


def conclusion():
    st.title("Conclusion and future work")
    s = planned_summary()
    st.markdown(f"""
- All five models forecast next-hour CPU better than the simple baseline.
- **ANN and Gradient Boosting are practically tied** as the most accurate.
- **Current CPU** is the strongest signal.
- In simulation, forecasting left **{saving(s, 10):.0f}% / {saving(s, 5):.0f}% less idle capacity** at the 10% / 5%
  violation targets. The benefit at 1% is much less reliable.
""")
    left, right = st.columns(2)
    with left:
        st.subheader("Limitations")
        st.markdown("""
- Synthetic data, not validated against real traces.
- Only CPU is forecast, one hour ahead.
- The simulation has no VM sizes, start-up delay, cooldowns or prices.
- The reactive rule is simpler than a real autoscaler.
- No real cost or SLA savings are proven.
""")
    with right:
        st.subheader("Future work")
        st.markdown("""
- Test on Google, Azure or Alibaba cluster traces.
- Try LSTM, GRU or Transformer models.
- Forecast several resources and time horizons.
- Connect to a realistic autoscaler such as Kubernetes HPA.
- Add forecast uncertainty to size safety buffers.
""")


PAGES = {"Overview": overview, "Dataset": dataset, "Model comparison": results, "Forecast replay": replay,
         "Feature analysis": features, "Autoscaling": autoscaling, "Conclusion": conclusion}

st.sidebar.title("☁️ Cloud Demand Forecasting")
page = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Synthetic data · scikit-learn · seed 42 unless stated")
if not (OUT / "autoscaling_by_seed.csv").exists():
    st.error("Results not found. Run train.py and then autoscale.py first.")
    st.stop()
PAGES[page]()

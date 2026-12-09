# Cloud resource demand prediction

One-hour-ahead CPU forecasting and an autoscaling simulation, rebuilt from
`Cloud Resource Prediction Report.docx`.

## Run

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python test_pipeline.py   # self-check
    .venv/bin/python train.py           # models, tables, figures 1-5 (about 4 min here)
    .venv/bin/python autoscale.py       # simulation, figure 6 (run after train.py)

## Website (for the presentation)

    .venv/bin/streamlit run app.py --server.address localhost

Open http://localhost:8501. It reads the saved files in `results/`, so nothing retrains.
`test_app.py` checks every page.

## Deploy (Streamlit Community Cloud, free)

Push this folder to GitHub, then at https://share.streamlit.io choose **Create app**, pick the
repository, set the main file to `app.py` and, under advanced settings, Python 3.12.

| File | Contents |
|---|---|
| `data.py` | synthetic data generator, features, chronological split |
| `train.py` | five models plus naive baseline, five seeds, feature ablation |
| `autoscale.py` | reactive vs predictive scaling |
| `app.py` | presentation website |
| `results/` | generated CSVs and figures |

`metrics.csv`, `predictions.csv`, `autoscaling.csv` and the figures use seed 42.
`metrics_by_seed.csv`, `metrics_seed_summary.csv`, `autoscaling_by_seed.csv` and
`autoscaling_seed_summary.csv` cover seeds 42, 1, 2, 3 and 4.

In the `autoscaling_*seed*` files, `planned` means the buffer was chosen from past data only
(use this for conclusions); `matched` means it was read off the test set so that every policy
has the same violation rate (a comparison aid). `bursts=False` repeats the run without bursts.

The report with the new results is `Cloud Resource Prediction Report - Updated.docx`;
the original is unchanged.

## Where this differs from the report

- **Results are new.** The original code was not available. Generator constants, Decision Tree
  depth (10) and unlisted MLP settings are our choices, so don't compare numbers directly with the report's.
- **18 features, not 17:** CPU at hour t is added.
- **32,190 usable rows:** every row has a full 6-hour history and a next-hour target.
- **Naive baseline added:** next hour = current hour.

## Limits

- The data is synthetic and has not been checked against real cloud traces.
- The simulation assumes continuous capacity that is ready within the hour. It has no instance
  sizes, cooldowns, prices or latency, so "violation" means only demand above capacity.
- Buffers chosen in advance do not hit their violation targets exactly.
- The reactive policy is a "current CPU + buffer" rule,
  not a threshold autoscaler such as Kubernetes HPA.

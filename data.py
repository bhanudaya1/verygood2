"""Step 1-2: seeded synthetic telemetry (report section 10) and features (section 11)."""
import numpy as np
import pandas as pd

# The report names these components but gives no constants; the values here are our assumptions.
TIERS = {"small": (2, 4, 30.0), "medium": (4, 8, 38.0), "large": (8, 16, 45.0)}  # vcpu, GB, baseline CPU %


def generate(seed=42, n_vms=30, days=45, burst_prob=0.01):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-06-01", periods=days * 24, freq="h")
    n = len(ts)
    frames = []
    for i in range(n_vms):
        tier = rng.choice(list(TIERS))
        vcpu, mem_gb, base = TIERS[tier]
        base += rng.uniform(-4, 4)
        diurnal = rng.uniform(15, 25) * np.sin(2 * np.pi * (ts.hour.values - rng.uniform(8, 12)) / 24)
        weekly = np.where(ts.dayofweek >= 5, rng.uniform(0.75, 0.9), 1.0)
        trend = np.linspace(0, rng.uniform(2, 6), n)
        noise = np.zeros(n)
        for t in range(1, n):
            noise[t] = 0.6 * noise[t - 1] + rng.normal(0, 3.5)
        burst = np.where(rng.random(n) < burst_prob, rng.uniform(15, 35, n), 0)
        cpu = np.clip((base + diurnal) * weekly + trend + noise + burst, 1, 100)
        net_in = np.clip(2.0 * cpu + rng.normal(0, 12, n), 0, None)
        frames.append(pd.DataFrame({
            "timestamp": ts, "vm_id": f"vm_{i:02d}", "vm_tier": tier,
            "vcpu_allocated": vcpu, "mem_allocated_gb": float(mem_gb),
            "cpu_util_pct": cpu,
            "mem_util_pct": np.clip(20 + 0.7 * cpu + rng.normal(0, 5, n), 0, 100),
            "net_in_mbps": net_in,
            "net_out_mbps": np.clip(0.7 * net_in + rng.normal(0, 8, n), 0, None),
            "disk_io_mbps": np.clip(0.8 * cpu + rng.normal(0, 7, n), 0, None),
            "active_tasks": np.clip(np.round(1.5 * cpu + rng.normal(0, 6, n)), 0, None).astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


FEATURES = [
    "cpu_util_pct",  # CPU at hour t: missing from the report's feature list
    "cpu_lag1", "cpu_lag2", "cpu_lag3", "mem_lag1", "net_in_lag1",
    "cpu_roll_mean3", "cpu_roll_mean6", "cpu_roll_std3",
    "hour_of_day", "day_of_week", "is_weekend",
    "tier_small", "tier_medium", "tier_large",
    "vcpu_allocated", "mem_allocated_gb", "active_tasks",
]
TARGET = "target_cpu_next"


def add_features(raw):
    df = raw.sort_values(["vm_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("vm_id")
    for k in (1, 2, 3):
        df[f"cpu_lag{k}"] = g["cpu_util_pct"].shift(k)
    df["mem_lag1"] = g["mem_util_pct"].shift(1)
    df["net_in_lag1"] = g["net_in_mbps"].shift(1)
    # Rolling stats use past values only (t-1 and earlier), as in the report.
    for name, w, stat in (("mean3", 3, "mean"), ("mean6", 6, "mean"), ("std3", 3, "std")):
        df[f"cpu_roll_{name}"] = g["cpu_util_pct"].transform(lambda s: s.shift(1).rolling(w).agg(stat))
    df["hour_of_day"] = df.timestamp.dt.hour
    df["day_of_week"] = df.timestamp.dt.dayofweek
    df["is_weekend"] = (df.day_of_week >= 5).astype(int)
    for tier in TIERS:
        df[f"tier_{tier}"] = (df.vm_tier == tier).astype(int)
    df[TARGET] = g["cpu_util_pct"].shift(-1)
    return df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)


def split(df):
    """Chronological 80/20 split on timestamp."""
    cutoff = df.timestamp.quantile(0.8)
    return df[df.timestamp < cutoff], df[df.timestamp >= cutoff]

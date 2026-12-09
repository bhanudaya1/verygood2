"""Self-check: row counts, no leakage across time or VMs. Run: python test_pipeline.py"""
import numpy as np

from data import FEATURES, TARGET, add_features, generate, split

raw = generate()
assert len(raw) == 32_400 and raw.vm_id.nunique() == 30
assert raw.equals(generate()), "same seed must give same data"

df = add_features(raw)
assert len(df) == 30 * (45 * 24 - 6 - 1) == 32_190
assert len(FEATURES) == 18 and TARGET not in FEATURES

for _, vm in raw.groupby("vm_id"):
    cpu = vm.set_index("timestamp").cpu_util_pct
    row = df[df.vm_id == vm.vm_id.iloc[0]].iloc[100]
    i = cpu.index.get_loc(row.timestamp)
    assert row.cpu_util_pct == cpu.iloc[i]
    assert row.cpu_lag1 == cpu.iloc[i - 1] and row.cpu_lag3 == cpu.iloc[i - 3]
    assert np.isclose(row.cpu_roll_mean6, cpu.iloc[i - 6:i].mean())
    assert row[TARGET] == cpu.iloc[i + 1]

train, test = split(df)
assert train.timestamp.max() < test.timestamp.min()
assert 0.79 < len(train) / len(df) < 0.81
print("all checks passed")

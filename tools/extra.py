"""Aggregate saved controls and all policy settings without simulating models."""

import pandas as pd
import numpy as np
from layout import root, out
from summarize import load_all

a = pd.read_csv(root / "exact/exact.csv", float_precision="round_trip")
assert len(a) == 5184
x = a.pivot(
    index="n F L p rep a0 a1".split(), columns="method", values="success"
).reset_index()
x["LP_minus_Max_pp"] = 100 * (x.LP - x.Max)
x["LP_minus_ML_pp"] = 100 * (x.LP - x.ML)
x["Root_minus_LP_pp"] = 100 * (x.Root - x.LP)
x.to_csv(out / "lp_pairs.csv", index=False)
print("Short-block means by method")
print(a.groupby("method")[["success", "wrong", "fa0", "fa1"]].mean())
print(
    "Root exceeds same-family budget",
    ((a.method == "Root") & (a.fa1 > a.a1 + 2e-7)).sum(),
)
print("Largest Max gap in percentage points", x.LP_minus_Max_pp.max())
print("Reference cell")
print(
    a.query("n==11 and p==0.08 and a0==0.10")
    .groupby("method")[["success", "fa0", "fa1"]]
    .mean()
)
for group in [["n", "p", "a0", "a1"], ["n", "p", "a0", "a1", "F", "L"]]:
    x.groupby(group)[
        [
            "Root",
            "LP",
            "Max",
            "ML",
            "LP_minus_Max_pp",
            "LP_minus_ML_pp",
            "Root_minus_LP_pp",
        ]
    ].mean().to_csv(out / ("lp_widths.csv" if "F" in group else "lp_settings.csv"))
for fn, n in [("cut_surface", 1681), ("cut_series", 198), ("exact_controls", 66)]:
    f = pd.read_csv(root / "spectrum" / (fn + ".csv"))
    assert len(f) == n
    if fn == "cut_surface":
        print("Surface origin")
        print(f.query("design_z0==0 and design_z1==0").to_string(index=False))
    elif fn == "cut_series":
        print("Cut probabilities at maximum length")
        print(f.query("n==65536 and face=='both'").to_string(index=False))
    else:
        print("Largest controls")
        print(f.query("n==65536").to_string(index=False))
one, two = load_all()
lab = pd.read_csv(root / "labels/labels.csv")
stats = []
for br, df, names in [
    ("random", one, ["n", "method", "retained"]),
    ("selection", two, ["policy", "alpha", "method", "retained"]),
    ("labels", lab, ["policy", "method", "retained"]),
]:
    for keys, h in df.groupby(names):
        by = h.groupby(["task", "arch"]).success
        assert by.size().nunique() == 1
        row = {
            "block": br,
            **dict(zip(names, keys)),
            "panels": len(h),
            "strata": by.ngroups,
            "panel_se": np.sqrt((by.var() / by.size()).sum()) / by.ngroups,
        }
        if br != "selection":
            row["alpha"] = 0.05
        if br != "random":
            row["n"] = 96
        else:
            row["policy"] = "Random"
        row.update(h[["success", "wrong", "fa0", "fa1", "top1"]].mean())
        stats.append(row)
pd.DataFrame(stats).to_csv(out / "all_panels.csv", index=False)
lab.groupby(["arch", "task", "policy", "method", "retained"])[
    ["success", "wrong", "fa0", "fa1", "top1"]
].mean().to_csv(out / "labels.csv")

"""Descriptive summaries from saved predictions and panel means only."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
from layout import root, out, branch

data = [240, 270, 325, 602, 31]
one = pd.concat(
    [
        pd.read_csv(root / branch(k) / str(k) / "trial.csv").assign(task=k, arch="base")
        for k in data
    ]
)
two = pd.concat(
    [
        pd.read_csv(root / "selection" / f"{a}{k}" / "trial.csv").assign(task=k, arch=a)
        for a in ["tree", "relu"]
        for k in data
    ]
)
labels = pd.read_csv(root / "labels/labels.csv")
assert len(labels) == 4680
keys = ["task", "arch", "rep"]


def summary(data):
    w = data.groupby(["task", "arch"])
    by = w.success
    se = np.sqrt((by.var() / by.size()).sum()) / len(w)
    p = [
        data.success.mean(),
        se,
        data.wrong.mean(),
        data.fa0.mean(),
        data.fa1.mean(),
        data.top1.mean(),
    ]
    print(" ".join(f"{x*100:.2f}" for x in p))


def paired(x, y):
    d = x.set_index(keys).success - y.set_index(keys).success
    assert not d.isna().any() and len(d) == 120
    by = d.groupby(level=[0, 1])
    s = np.sqrt((by.var() / by.size()).sum()) / len(by)
    print(
        "delta",
        *(
            f"{100*x:.2f}"
            for x in [d.mean(), s, d.mean() - 1.96 * s, d.mean() + 1.96 * s]
        ),
        "WLT",
        *(int(x) for x in [(d > 0).sum(), (d < 0).sum(), (d == 0).sum()]),
    )


for x, d in one[one.method == "Envelope"].groupby(["n", "retained"]):
    print("random", x, end=" ")
    summary(d)
for x, d in two[(two.method == "Envelope") & (two.policy == "Within")].groupby(
    ["alpha", "retained"]
):
    print("Within", x, end=" ")
    summary(d)
print("pivots of 16")
for x, d in one[(one.method == "Envelope") & (one.retained == 4)].groupby(
    ["task", "n"]
):
    print(
        x,
        round(d.success.mean() * 100, 2),
        round(d.errors.mean(), 2),
        round(d.zeroErr.mean() * 100, 2),
    )
print("label study")
for x, d in labels[labels.retained == 4].groupby(["policy", "method"]):
    print(x, end=" ")
    summary(d)
for mode in ["Random", "Vote", "Within"]:
    h = labels.query('policy==@mode and method=="Label" and retained==4')
    for method in ["Envelope", "Holm"]:
        v = two.query(
            "policy==@mode and method==@method and retained==4 and alpha==0.05"
        )
        print(mode, "Label-", method, end=" ")
        paired(h, v)
loc = labels.query('policy=="Local" and method=="Label" and retained==4')
paired(loc, labels.query('policy=="Local" and method=="Holm" and retained==4'))
for p in ["Vote", "Within", "Local"]:
    h = labels.query('policy==@p and method=="Label" and retained==4')
    print(
        "label by group",
        p,
        h.groupby(["arch", "task"]).success.mean().mul(100).round(2),
    )
for p in ["Total", "Vote", "Random"]:
    print("policy", p)
    paired(
        two.query(
            'policy=="Within" and method=="Envelope" and retained==4 and alpha==0.05'
        ),
        two.query('policy==@p and method=="Envelope" and retained==4 and alpha==0.05'),
    )
# Recompute label-only contrasts from the saved scores.
mx = 0.0
for (a, k, j), sub in labels.groupby(["arch", "task", "rep"]):
    with np.load(root / "labels" / f"{a}{k}_{j}.npz") as obj:
        fits = {n: obj[n] for n in obj.files}
    assert len(set(fits["localIndices"])) == 96
    for d in sub.itertuples():
        g, z = fits[d.policy + d.method]
        tau = max(np.sort(z[:199])[-10], np.sort(z[399:598])[-10])
        A = z > tau
        start = 798 + 128 * (d.retained // 2 - 1)
        pred = g[start : start + 128] == np.arange(128) // 8
        acc = A[start : start + 128]
        check = [
            (acc & pred).mean(),
            (acc & ~pred).mean(),
            A[199:399].mean(),
            A[598:798].mean(),
            pred.mean(),
        ]
        mx = max(
            mx,
            float(
                abs(np.array(check) - [d.success, d.wrong, d.fa0, d.fa1, d.top1]).max()
            ),
        )
assert mx < 1e-12
print("labels recalculated", len(labels), "max error", mx)
for p in ["Random", "Vote", "Within", "Local"]:
    for s in (2, 4, 6):
        h = labels.query('policy==@p and method=="Label" and retained==@s')
        pool = labels if p == "Local" else two[two.alpha == 0.05]
        h0 = pool.query('policy==@p and method=="Holm" and retained==@s')
        print(
            p,
            s,
            "Label vs Holm",
            *(f"{100*x.success.mean():.2f}" for x in (h, h0)),
            end=" ",
        )
        paired(h, h0)
        if p == "Vote" and s == 4:
            print("Label vs Holm by task, Vote, retained=4")
            a = h.groupby(["arch", "task"]).success.mean()
            b = h0.groupby(["arch", "task"]).success.mean()
            print(pd.concat([a, b, a - b], axis=1).mul(100).round(4))

"""Describe same-family false attributions in the archived selection panels.

The held-out maximum is chosen after seeing four noisy frequencies. It is a
descriptive statistic of the sample, with no population worst-case guarantee.
"""

import argparse
import csv
from pathlib import Path
from statistics import fmean
import numpy as np


def summarize(root, target):
    rows = []
    for arch in ("tree", "relu"):
        for task in (240, 270, 325, 602, 31):
            for rep in range(12):
                path = root / f"{arch}{task}" / f"panel{rep:02d}.npz"
                with np.load(path, allow_pickle=False) as panel:
                    scores = panel["WithinEnvelope"][1]
                    base = panel["base"]
                    parents = panel["ids"][598:798, :8]
                assert scores.shape == (1182,) and np.isfinite(scores).all()
                assert base.shape == (4, 8) and parents.shape == (200, 8)
                matches = (parents[:, None, :] == base[None, :, :]).all(axis=2)
                multiplicity = matches.sum(axis=1)
                if not (multiplicity == 1).all():
                    raise ValueError(
                        f"{path.name} in {path.parent.name} has "
                        f"{sum(multiplicity == 0)} unmatched and "
                        f"{sum(multiplicity > 1)} ambiguous test rows"
                    )
                size = matches.sum(axis=0)
                if size.min() == 0:
                    raise ValueError(f"Unobserved family in {path}")
                c0, c1 = scores[:199], scores[399:598]
                test = scores[598:798]
                t0, t1 = np.sort(c0)[-10], np.sort(c1)[-10]
                threshold = max(t0, t1)
                named = test > threshold
                # The strict test rejects ties at the tenth-largest score.
                rank0 = (c0[:, None] >= test[None, :]).sum(axis=0)
                rank1 = (c1[:, None] >= test[None, :]).sum(axis=0)
                assert np.array_equal(named, (rank0 < 10) & (rank1 < 10))
                hits = matches[named].sum(axis=0)
                rate = hits / size
                assert size.sum() == 200 and hits.sum() == named.sum()
                pooled = named.mean()
                assert abs(np.average(rate, weights=size) - pooled) < 1e-14
                row = dict(
                    arch=arch, task=task, rep=rep, c0=t0, c1=t1, threshold=threshold
                )
                for j in range(4):
                    row[f"n{j}"] = int(size[j])
                    row[f"false{j}"] = int(hits[j])
                    row[f"rate{j}"] = rate[j]
                row.update(
                    n_min=int(size.min()),
                    n_max=int(size.max()),
                    n_range=int(np.ptp(size)),
                    rate_min=rate.min(),
                    rate_max=rate.max(),
                    rate_range=np.ptp(rate),
                    rate_equal=rate.mean(),
                    rate_pooled=pooled,
                    false_total=int(hits.sum()),
                )
                rows.append(row)
    assert len(rows) == 120
    with target.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print("120 registries, 480 family cells, 24000 unique parent matches")
    print("Total false attributions", sum(r["false_total"] for r in rows))
    for k in (
        "n_min",
        "n_max",
        "n_range",
        "rate_min",
        "rate_max",
        "rate_range",
        "rate_equal",
        "rate_pooled",
    ):
        a = [r[k] for r in rows]
        print(k, "mean", fmean(a), "min", min(a), "max", max(a))
    print(
        "The extrema are selected after observing the four empirical rates per registry."
    )
    print(
        "They include sampling variation and provide no population worst-case guarantee."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    summarize(args.selection, args.output_csv)

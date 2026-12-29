"""Exact descriptive reaggregation of retained scores. Pass selection directory and output CSV."""

from pathlib import Path
from math import comb
import numpy as np, csv, sys
from scipy.stats import hypergeom, binom


def calc(root, target):
    paths = sorted(root.glob("*/panel*.npz"))
    assert len(paths) == 120
    rank = []
    for p in paths:
        with np.load(p) as panel:
            pred, score = panel["WithinEnvelope"]
        assert np.isfinite(score).all() and len(score) == 1182
        rank.append(
            (
                [
                    199 - np.searchsorted(np.sort(c), score, side="left")
                    for c in (score[:199], score[399:598])
                ],
                pred[926:1054] == np.arange(128) // 8,
            )
        )
    data = []
    for m in [19, 39, 59, 99, 199]:
        k = (m + 1) // 20
        for cut in sorted(
            {
                k,
                1,
                *[
                    z
                    for q in (0.025, 0.05)
                    for z in [
                        max(
                            [
                                h
                                for h in range(1, k + 1)
                                if binom.cdf(h - 1, m, 0.05) <= q
                            ],
                            default=0,
                        )
                    ]
                    if z
                ],
            }
        ):
            # Given b calibration scores >= test score, the passing event is a lower hypergeometric tail.
            h = np.array(
                [
                    sum(comb(b, j) * comb(199 - b, m - j) for j in range(cut))
                    / comb(199, m)
                    for b in range(200)
                ]
            )
            assert (
                np.max(np.abs(h - hypergeom.cdf(cut - 1, 199, np.arange(200), m)))
                < 1e-11
            )
            vals = []
            for (r0, r1), hit in rank:
                prob = h[r0] * h[r1]
                g = prob[926:1054]
                vals.append(
                    [
                        np.mean(g * hit),
                        np.mean(g * (~hit)),
                        np.mean(prob[199:399]),
                        np.mean(prob[598:798]),
                    ]
                )
            out = np.mean(vals, axis=0)
            if m == 199 and cut == 10:
                assert abs(out[0] - 0.70319) < 0.0001
            row = [m, cut, binom.cdf(cut - 1, m, 0.05), *out]
            data.append(row)
            print(m, cut, " ".join("%.5f" % (x * 100) for x in row[2:]))
    with target.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow("m k tail_at_05 correct wrong fa0 fa1".split())
        w.writerows(data)


if __name__ == "__main__":
    calc(Path(sys.argv[1]), Path(sys.argv[2]))

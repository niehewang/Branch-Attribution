"""Secondary analysis of existing panels. Candidate labels and group IDs only."""

import numpy as np, csv, sys
from pathlib import Path
from scipy.special import xlogy, logsumexp
from models import vote, pmf, select, similarities, holm, N, T, M, IDS


def score(reg, y, c):
    # calibration models used only for rank thresholds
    counts = reg[:, None, :] == y[None, :, :]
    freq = counts.reshape(4, 4, len(y), -1).sum(1)
    residual = counts.sum(2) - freq.sum(2).repeat(4, axis=0) / 4
    q0 = (freq.sum(0) + 0.25) / (16 + 0.25 * c)
    q = ((freq + 0.25) + 2 * q0[None, :, :]) / (6 + 0.25 * c)
    # empirical weights are fixed, no parameter access
    log_lik = np.stack(
        [np.log(0.75 * q[i // 4] + 0.25 * counts[i]).sum(1) for i in range(16)]
    )
    sib = logsumexp(np.log(q).sum(2), axis=0) - np.log(4)
    back = np.log(q0).sum(1)
    return {
        "Centered": (residual.argmax(0), residual.max(0)),
        "Label": (
            log_lik.argmax(0),
            log_lik.max(0) - np.maximum(back, sib) - np.log(16),
        ),
    }


def rank(reg, c):
    p = np.stack([pmf(row, c) for row in reg.reshape(4, 4, -1)])
    return -xlogy(p, p).sum(2).mean(0)


def run(path):
    src = path.parent / "selection"
    truth = np.arange(16).repeat(8)
    with (path / "labels.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "arch task rep policy method retained success wrong fa0 fa1 top1".split()
        )
        for arch in ["tree", "relu"]:
            for k in IDS:
                root = src / (arch + str(k))
                bank = np.load(root / "bank.npz")
                t = bank["t"]
                b = bank["bank"]
                c = {240: 6, 270: 6, 325: 11, 602: 7, 31: 7}[k]
                for j in range(12):
                    d = np.load(root / ("panel%02d.npz" % j))
                    reg = d["reg"]
                    ids = d["ids"]
                    rec = {}
                    for mode in ["Random", "Vote", "Within", "Local"]:
                        if mode == "Local":
                            ix = np.argsort(-rank(reg, c), kind="stable")[:96]
                            y = vote(b[:, ix], ids, c)
                        else:
                            m = ["Random", "Vote", "Total", "Within"].index(mode)
                            s = d["inv"].reshape(4, 96)[m]
                            ix = d["U"][s]
                            y = d["y"][:, s]
                        x = reg[:, ix]
                        scores = score(x, y, c)
                        if mode == "Local":
                            af = similarities(x, y, t[ix], c)
                            for name, v in zip(["Agree", "FBI", "AKH", "SAC"], af):
                                scores[name] = (v.argmax(1), v.max(1))
                            # use independently sampled controls for this newly selected view
                            rng = np.random.default_rng(
                                713000 + 100 * k + j + (100000 if arch == "relu" else 0)
                            )
                            ctr = vote(b[:, ix], rng.integers(384, size=(8, 16)), c)
                            ctrA = np.stack(
                                [(r[None, :] == y).mean(1) for r in ctr], axis=1
                            )
                            scores["Holm"] = holm(np.column_stack([af[0], ctrA]), 96)
                        for name, (g, z) in scores.items():
                            assert np.isfinite(z).all()
                            tau = max(
                                select(z[:N], 0.05), select(z[N + T : 2 * N + T], 0.05)
                            )
                            ac = z > tau
                            rec[mode + name] = np.array([g, z])
                            for r, h in enumerate([2, 4, 6]):
                                sl = slice(
                                    2 * (N + T) + 128 * r, 2 * (N + T) + 128 * (r + 1)
                                )
                                ok = g[sl] == truth
                                w.writerow(
                                    [
                                        arch,
                                        k,
                                        j,
                                        mode,
                                        name,
                                        h,
                                        (ac[sl] & ok).mean(),
                                        (ac[sl] & ~ok).mean(),
                                        ac[N : N + T].mean(),
                                        ac[2 * N + T : 2 * N + 2 * T].mean(),
                                        ok.mean(),
                                    ]
                                )
                        if mode == "Local":
                            rec.update(localIndices=ix, response=y, controls=ctr)
                    np.savez_compressed(path / f"{arch}{k}_{j}.npz", **rec)
                print(arch, k, flush=True)


def test():
    x = np.zeros((16, 96), int)
    x[0, 0] = 1
    x[4:8, 1] = 1
    y = np.vstack([x[0], x[2]])
    s = score(x, y, 2)
    assert s["Centered"][1][0] == 0.75 and s["Centered"][0][0] == 0
    assert rank(x, 2)[0] > rank(x, 2)[1] and rank(x, 2)[2] == rank(x, 2)[1]
    assert np.isfinite(s["Label"][1]).all()
    assert np.all(score(1 - x, 1 - y, 2)["Label"][1] == s["Label"][1])
    print("controls OK")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(Path(sys.argv[1]))

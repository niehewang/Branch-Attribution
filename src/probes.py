"""Fresh panels. Rank public probes without using the investigated response."""

import numpy as np
from scipy.special import xlogy, logsumexp
from models import (
    IDS,
    vote,
    pmf,
    load,
    similarities,
    holm,
    select,
    M,
    N,
    T,
    R,
    ExtraTreeClassifier,
)
from pathlib import Path
import time, sys, csv

K = 2048
B = 96


def bank_builder(k, arch):
    X, Y, V, Z = load(k)
    c = int(Y.max()) + 1
    rng = np.random.default_rng(823410 + k + (10000 if arch == "relu" else 0))
    idx = rng.choice(len(Z), K, replace=False)
    v = V[idx]
    t = Z[idx]
    rows = rng.choice(len(Y), min(16000, len(Y)), replace=False)
    x = X[rows]
    a = Y[rows]
    if arch == "relu":
        center = x.mean(0, dtype=float)
        scale = x.std(0, dtype=float).clip(0.0001)
        w = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], 512))
        x = np.maximum((x - center) / scale @ w, 0)
        v = np.maximum((v - center) / scale @ w, 0)
    bank = []
    for j in range(384):
        u = rng.choice(len(a), 4096, replace=False)
        if arch == "tree":
            model = ExtraTreeClassifier(
                random_state=7400000 + k * 1000 + j,
                max_features="sqrt",
                min_samples_leaf=2,
            )
            model.fit(x[u], a[u])
            h = model.predict(v)
        else:
            cols = rng.choice(512, 96, replace=False)
            z = x[np.ix_(u, cols)]
            coef = np.linalg.solve(z.T @ z + np.eye(96), z.T @ np.eye(c)[a[u]])
            h = (v[:, cols] @ coef).argmax(1)
        bank.append(h)
    return np.asarray(bank, "u1"), t, c, idx, rng


def H(p):
    return -xlogy(p, p).sum(-1)


def utilities(w):
    m = w.mean(0)
    groups = w.reshape(4, 4, *m.shape).mean(1)
    h = H(w).mean(0)
    return H(m) - h, H(groups).mean(0) - h


def experiment(bank, t, c, rng, path, j, writer):
    def draw(m, n):
        return rng.integers(len(bank), size=(m, n))

    base = draw(4, 8)
    a = base.repeat(4, 0)
    b = draw(M, 8)

    def fresh(row, m):
        return np.c_[np.tile(row, (m, 1)), draw(m, 8)]

    def keep(i, s, m):
        ix = rng.random((m, 8)).argsort(1)[:, :s]
        return np.c_[np.tile(a[i], (m, 1)), b[i, ix], draw(m, 8 - s)]

    reg = vote(bank, np.c_[a, b], c)
    est = np.stack([pmf(vote(bank, keep(i, 4, 32), c), c) for i in range(M)])
    total, within = utilities(est)
    assert np.all(total + 1e-10 >= within) and within.min() > -1e-10
    agreement = H(pmf(reg, c))

    def top(u):
        return np.argsort(-u, kind="stable")[:B]

    policies = {
        "Random": np.arange(B),
        "Vote": top(agreement),
        "Total": top(total),
        "Within": top(within),
    }
    # The union is only a vectorization device. Every procedure sees 96 suspect values.
    U, inv = np.unique(np.hstack(list(policies.values())), return_inverse=True)
    short = bank[:, U]
    p0 = pmf(vote(short, draw(R * 4, 16), c), c)
    p1 = np.stack([pmf(vote(short, fresh(r, R), c), c) for r in base])
    W = np.stack([pmf(vote(short, keep(i, 4, R), c), c) for i in range(M)])
    ctrl = vote(short, draw(8, 16), c)
    ids = [draw(N + T, 16), np.c_[base[rng.integers(4, size=N + T)], draw(N + T, 8)]]
    for s in [2, 4, 6]:
        ids.append(np.vstack([keep(i, s, 8) for i in range(M)]))
    ids = np.vstack(ids)
    y = vote(short, ids, c)
    truth = np.repeat(np.arange(M), 8)
    collect = {}
    for mode, ix in zip(policies, inv.reshape(4, B)):

        def ll(p):
            return np.log(p[ix, y[:, ix]]).sum(1)

        l0 = ll(p0)
        l1 = logsumexp(np.stack([ll(v) for v in p1]), axis=0) - np.log(4)
        lw = np.column_stack([ll(v) for v in W])
        g = lw.argmax(1)
        z = lw.max(1) - np.log(M)
        x0 = reg[:, U[ix]]
        labels = t[U[ix]]
        aa, fbi, akh, sac = similarities(
            np.vstack([x0, ctrl[:, ix]]), y[:, ix], labels, c
        )

        def rank(x):
            return x[:, :M].argmax(1), x[:, :M].max(1)

        predscore = dict(
            Agree=rank(aa),
            FBI=rank(fbi),
            AKH=rank(akh),
            SAC=rank(sac),
            Holm=holm(aa, B),
            Flat=(g, z - l0),
            Family=(g, z - l1),
            Envelope=(g, z - np.maximum(l0, l1)),
            Posterior=(g, z + np.log(M) - logsumexp(lw, axis=1)),
            Mix=(g, z - np.logaddexp(l0, l1) + np.log(2)),
        )
        for name, (pred, score) in predscore.items():
            assert np.isfinite(score).all()
            collect[mode + name] = np.array([pred, score])
            for alpha in [0.01, 0.05, 0.1]:
                threshold = max(
                    select(score[:N], alpha), select(score[N + T : 2 * N + T], alpha)
                )
                acc = score > threshold
                f0 = acc[N : N + T].mean()
                f1 = acc[2 * N + T : 2 * N + 2 * T].mean()
                for h, s in enumerate([2, 4, 6]):
                    sl = slice(2 * (N + T) + h * M * 8, 2 * (N + T) + (h + 1) * M * 8)
                    right = pred[sl] == truth
                    writer.writerow(
                        [
                            j,
                            mode,
                            alpha,
                            name,
                            s,
                            (right & acc[sl]).mean(),
                            (~right & acc[sl]).mean(),
                            right.mean(),
                            f0,
                            f1,
                            threshold,
                            within[U[ix]].mean(),
                            total[U[ix]].mean(),
                            (x0 == labels).mean(),
                            (reg == t).mean(),
                        ]
                    )
    np.savez_compressed(
        path / f"panel{j:02d}.npz",
        base=base,
        private=b,
        reg=reg,
        U=U,
        inv=inv,
        ctrl=ctrl,
        ids=ids,
        y=y,
        p0=p0,
        p1=p1,
        W=W,
        total=total,
        within=within,
        **collect,
    )


def run(path):
    for arch in ["tree", "relu"]:
        for k in IDS:
            tic = time.time()
            p = path / (arch + str(k))
            p.mkdir()
            bank, t, c, probe, rng = bank_builder(k, arch)
            np.savez_compressed(p / "bank.npz", bank=bank, t=t, probe=probe)
            with (p / "trial.csv").open("x", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    "rep policy alpha method retained success wrong top1 fa0 fa1 threshold gain total selectedAcc accReg".split()
                )
                for j in range(12):
                    experiment(bank, t, c, rng, p, j, w)
                    f.flush()
            print(arch, k, round(time.time() - tic, 2), flush=True)


def test():
    z = np.zeros((16, 3, 2))
    z[:, :, 0] = 1
    z[::2, 1] = [0, 1]
    z[:8, 2] = [0, 1]
    a, b = utilities(z)
    assert np.allclose(a, [0, np.log(2), np.log(2)]) and np.allclose(
        b, [0, np.log(2), 0]
    )
    assert all(
        select(np.arange(199), q) == 199 - int(q * 200) for q in [0.01, 0.05, 0.1]
    )
    assert np.allclose(np.linalg.solve(2 * np.eye(96), np.ones(96)), 0.5)

    # toy end-to-end dry run, no learned bank
    class Null:
        count = 0

        def writerow(self, row):
            assert len(row) == 15 and 0 <= row[5] + row[6] <= 1
            self.count += 1

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(4)
        w = Null()
        experiment(
            rng.integers(3, size=(32, 160), dtype="u1"),
            rng.integers(3, size=160),
            3,
            rng,
            Path(tmp),
            0,
            w,
        )
        assert w.count == 360
    print(
        "checked non-informative, conditional, between-family probes, three ranks, toy pipeline and counts"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(Path(sys.argv[1]))

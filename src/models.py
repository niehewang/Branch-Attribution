"""Hierarchical forest trial. Run with one BLAS thread. Data archives in ./data."""

import io, sys, zipfile, time, json, hashlib, csv, gzip
from pathlib import Path
import numpy as np
from scipy.special import xlogy, logsumexp, ndtr
from sklearn.tree import ExtraTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_svmlight_file
from sklearn.preprocessing import LabelEncoder

IDS = [240, 270, 325, 602, 31]
K = 512
R = 128
M = 16
N = 199
T = 200


def load(k):
    z = zipfile.ZipFile("data/%s.zip" % k)

    def get(p):
        return np.loadtxt(io.BytesIO(z.read(p)), dtype=np.float32)

    if k == 240:
        z = zipfile.ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip")))
        xy = [
            (
                get(f"UCI HAR Dataset/{s}/X_{s}.txt"),
                get(f"UCI HAR Dataset/{s}/y_{s}.txt") - 1,
            )
            for s in ["train", "test"]
        ]
        return xy[0][0], xy[0][1].astype(int), xy[1][0], xy[1][1].astype(int)
    if k == 270:
        data = []
        for b in range(1, 11):
            lines = [
                x.split(b";")[0] + b" " + x.split(b" ", 1)[1]
                for x in z.read(f"batch{b}.dat").splitlines()
                if x.strip()
            ]
            x, y = load_svmlight_file(
                io.BytesIO(b"\n".join(lines)),
                n_features=128,
                zero_based=False,
                dtype=np.float32,
            )
            data.append((x.toarray(), y))
        X = np.vstack([q[0] for q in data])
        y = np.concatenate([q[1] for q in data])
    if k == 325:
        a = get("Sensorless_drive_diagnosis.txt")
        X, y = a[:, :-1], a[:, -1]
    if k == 602:
        from scipy.io import arff

        a, _ = arff.loadarff(
            io.StringIO(z.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode("latin1"))
        )
        X = np.column_stack([a[c] for c in a.dtype.names[:-1]]).astype("f")
        y = a[a.dtype.names[-1]]
    if k == 31:
        import pandas as pd

        a = pd.read_csv(
            io.BytesIO(z.read("covtype.data.gz")),
            compression="gzip",
            header=None,
            dtype=np.float32,
        ).values
        X, y = a[:, :-1], a[:, -1]
    y = LabelEncoder().fit_transform(y)
    it, iv = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=610 + k
    )
    return X[it], y[it], X[iv], y[iv]


def vote(bank, ix, c):
    # [draw,slot] -> [draw,probe]
    b = len(ix)
    n = bank.shape[-1]
    r = np.zeros((b, n, c), np.uint8)
    offs = c * np.arange(b * n)
    flat = r.ravel()
    for j in range(ix.shape[1]):
        flat[offs + bank[ix[:, j]].ravel()] += 1
    return r.argmax(2).astype("u1")


def pmf(v, c):
    n = v.shape[1]
    a = np.bincount((v + c * np.arange(n)).ravel(), minlength=n * c).reshape(n, c)
    return (a + 0.25) / (len(v) + 0.25 * c)


def ll(p, y):
    return np.log(p[np.arange(y.shape[1]), y]).cumsum(1)[:, [31, 95, 255, 511]]


def ent(x):
    return -xlogy(x, x) - xlogy(1 - x, 1 - x)


def similarities(x, y, t, c):
    # columns are registered models plus unregistered controls
    n = x.shape[1]
    X = x == t
    Y = y == t
    u = Y.mean(1)[:, None]
    v = X.mean(1)[None, :]
    a = Y.astype(float) @ X.T / n
    cells = [a, u - a, v - a, 1 - u - v + a]
    assert all(q.min() > -1e-12 for q in cells)
    Hxy = -sum(xlogy(p, p) for p in [np.maximum(q, 0.0) for q in cells])
    h = np.minimum(ent(u), ent(v))
    fbi = np.divide(ent(u) + ent(v) - Hxy, h, out=np.zeros_like(a), where=h > 1e-12)
    agree = np.empty_like(a)
    akh = np.empty_like(a)
    sac = np.empty_like(a)
    ycount = sum((y == i).sum(1) ** 2 for i in range(c))
    shift = np.arange(len(y))[:, None] * c * c
    for j, row in enumerate(x):
        eq = y == row
        agree[:, j] = eq.mean(1)
        akh[:, j] = eq[:, ~X[j]].mean(1) if (~X[j]).any() else 0.0
        hist = np.bincount(
            (shift + y.astype(int) * c + row).ravel(), minlength=len(y) * c * c
        ).reshape(len(y), -1)
        sac[:, j] = (
            1 - (ycount + (np.bincount(row) ** 2).sum() - 2 * (hist**2).sum(1)) / n**2
        )
    return agree, fbi, akh, sac


def holm(a, n):
    best = a.argmax(1)
    p = np.sort(a, axis=1)[:, ::-1]
    b = p[:, 0:1]
    v = (b + p[:, 1:]) / 2
    se = np.sqrt(2 * v * (1 - v) / n)
    z = np.divide(b - p[:, 1:], se, out=np.zeros_like(se), where=se > 0)
    # ascending raw p-values, number of remaining hypotheses
    pv = (ndtr(-z) * np.arange(1, p.shape[1])).max(1)
    return best, np.where(best < M, -pv, -1e10)


def select(score, cut):
    # strict upper rank. n_cal=199, alpha=.05 -> 10th largest
    i = int(np.floor(cut * (N + 1)))
    return np.sort(score)[-i] if i else np.inf


def trial(bank, t, c, rng, rep, path, writer):
    def draw(b, n):
        return rng.integers(len(bank), size=(b, n))

    def sample(bases, n):
        return np.concatenate([bases, draw(len(bases), n)], 1)

    base = draw(4, 8)
    a = base.repeat(4, 0)
    b = draw(M, 8)
    reg = vote(bank, np.c_[a, b], c)

    def related(cnt):
        return sample(base[rng.integers(4, size=cnt)], 8)

    def keep(row, s, cnt):
        sub = rng.random((cnt, 8)).argsort(1)[:, :s]
        return np.c_[np.tile(a[row], (cnt, 1)), b[row, sub], draw(cnt, 8 - s)]

    ids = [draw(N + T, 16), related(N + T)]
    for s in [2, 4, 6]:
        ids.append(np.vstack([keep(i, s, 8) for i in range(M)]))
    ids = np.vstack(ids)
    y = vote(bank, ids, c)
    ctrl = vote(bank, draw(8, 16), c)
    # registry-conditional, independent Monte Carlo, no calibration queries
    p0 = pmf(vote(bank, draw(R * 4, 16), c), c)
    p1 = np.stack(
        [pmf(vote(bank, sample(np.tile(row, (R, 1)), 8), c), c) for row in base]
    )
    w = np.stack([pmf(vote(bank, keep(i, 4, R), c), c) for i in range(M)])
    l0 = ll(p0, y)
    l1 = logsumexp(np.stack([ll(p, y) for p in p1]), axis=0) - np.log(4)
    lw = np.stack([ll(p, y) for p in w], axis=-1)
    guess = lw.argmax(2)
    top = lw.max(2) - np.log(M)
    truth = np.repeat(np.arange(M), 8)
    keep_scores = {}
    for j, n in enumerate([32, 96, 256, 512]):
        aa, fbi, akh, sac = similarities(
            np.vstack([reg, ctrl])[:, :n], y[:, :n], t[:n], c
        )
        assert all(np.isfinite(x).all() for x in (aa, fbi, akh, sac))

        def rank(x):
            return x[:, :M].argmax(1), x[:, :M].max(1)

        h, hs = holm(aa, n)
        g = guess[:, j]
        root = top[:, j] - l0[:, j]
        rel = top[:, j] - l1[:, j]
        methods = dict(
            Agree=rank(aa),
            FBI=rank(fbi),
            AKH=rank(akh),
            SAC=rank(sac),
            Holm=(h, hs),
            RawHolm=(h, hs),
            Flat=(g, root),
            Family=(g, rel),
            Envelope=(g, np.minimum(root, rel)),
            RootOnly=(g, root),
            Mix=(g, top[:, j] - np.logaddexp(l0[:, j], l1[:, j]) + np.log(2)),
        )
        for name, (pred, score) in methods.items():
            assert np.isfinite(score).all()
            c0 = select(score[:N], 0.05)
            c1 = select(score[N + T : 2 * N + T], 0.05)
            th = (
                -0.05
                if name == "RawHolm"
                else c0 if name == "RootOnly" else max(c0, c1)
            )
            acc = score > th
            f0 = acc[N : N + T].mean()
            f1 = acc[2 * N + T : 2 * N + 2 * T].mean()
            for z, s in enumerate([2, 4, 6]):
                idx = slice(2 * (N + T) + z * M * 8, 2 * (N + T) + (z + 1) * M * 8)
                ok = pred[idx] == truth
                writer.writerow(
                    [
                        rep,
                        n,
                        name,
                        s,
                        (acc[idx] & ok).mean(),
                        (acc[idx] & ~ok).mean(),
                        ok.mean(),
                        f0,
                        f1,
                        c0,
                        c1,
                        th,
                        (reg == t).mean(),
                        (y[idx] == t).mean(),
                        (reg[:, :n] != t[:n]).sum(1).mean(),
                        (reg[:, :n] == t[:n]).all(1).mean(),
                    ]
                )
            keep_scores[f"{name}{n}"] = np.array([pred, score])
    np.savez_compressed(
        path / ("panel%02d.npz" % rep),
        base=base,
        private=b,
        ids=ids,
        registered=reg,
        controls=ctrl,
        Y=y,
        p0=p0,
        p1=p1,
        W=w,
        **keep_scores,
    )


def run(path):
    for k in IDS:
        p = path / str(k)
        p.mkdir()
        start = time.time()
        X, Y, V, Z = load(k)
        c = int(max(Y) + 1)
        rng = np.random.default_rng(829000 + k)
        probe = rng.choice(len(Z), K, replace=False)
        t = Z[probe]
        bank = []
        for j in range(384):
            idx = rng.choice(len(Y), min(4096, len(Y)), replace=False)
            clf = ExtraTreeClassifier(
                random_state=k * 10000 + j, max_features="sqrt", min_samples_leaf=2
            )
            clf.fit(X[idx], Y[idx])
            bank.append(clf.predict(V[probe]))
        bank = np.array(bank, dtype=np.uint8)
        np.savez_compressed(
            p / "bank.npz",
            bank=bank,
            t=t,
            probe=probe,
            split=[len(Y), len(Z), X.shape[1], c],
        )
        print(k, X.shape, V.shape, c, "bank", round(time.time() - start, 2), flush=True)
        del X, Y, V, Z
        with (p / "trial.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "rep n method retained success wrong top1 fa0 fa1 c0 c1 threshold accReg accOut errors zeroErr".split()
            )
            for i in range(16):
                trial(bank, t, c, rng, i, p, w)
                f.flush()
        print(k, "done", round(time.time() - start, 2), flush=True)


def test(data=True):
    rng = np.random.default_rng(462)
    b = rng.integers(3, size=(10, 96), dtype="u1")
    ix = rng.integers(10, size=(7, 4))
    y = vote(b, ix, 3)
    assert all(
        np.bincount(b[ix[j], k]).argmax() == y[j, k]
        for j in range(7)
        for k in range(96)
    )
    z = similarities(b, y, b[-1], 3)
    assert (
        abs(
            z[3][0, 0] - 1 + np.mean((b[0, :, None] == b[0]) != (y[0, :, None] == y[0]))
        )
        < 1e-10
    )
    assert np.allclose(z[1][:, -1], 0) and np.allclose(z[2][:, -1], 0)
    assert select(np.arange(N), 0.05) == 189 and select(np.ones(N), 0.05) == 1
    assert holm(np.ones((1, 24)), 96)[1][0] < -0.05
    assert np.allclose(pmf(y, 3).sum(1), 1)
    assert (
        ExtraTreeClassifier(random_state=1).fit([[0], [1]], [0, 1]).predict([[0]])[0]
        == 0
    )
    for k in IDS if data else []:
        X, Y, V, Z = load(k)
        assert (
            len(Y) + len(Z)
            == {240: 10299, 270: 13910, 31: 581012, 325: 58509, 602: 13611}[k]
        )
        assert (
            len(V) == len(Z)
            and len(X) == len(Y)
            and np.isfinite(X).all()
            and np.isfinite(V).all()
        )
        print(k, X.shape, V.shape, flush=True)
        del X, Y, V, Z
    # Check zero joint counts in disjoint error sets.
    t = np.zeros(96, dtype="u1")
    x = t.copy()
    x[:1] = 1
    y = t.copy()
    y[1:4] = 1
    assert np.isfinite(similarities(x[None], y[None], t, 2)[1]).all()
    print("OK vote, SAC, zero entropy, boundary rank, negative controls, model")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(Path(sys.argv[1]))

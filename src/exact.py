"""Fully enumerated experiment. Python 3.12; SciPy HiGHS."""

from pathlib import Path
import numpy as np, sys, csv
from scipy.optimize import linprog


def lp(v, q, a):
    o = linprog(
        -v,
        A_ub=q,
        b_ub=a,
        bounds=(0, 1),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "threads": 1,
        },
    )
    assert o.success
    w = -o.ineqlin.marginals
    dual = w @ a + np.maximum(v - w @ q, 0).sum()
    assert abs(dual + o.fun) < 2e-6 and min(w) >= -1e-9
    return o.x, w


def cutoff(z, q, a):
    # Equal score levels form a single coin, including at the boundary.
    levels, j = np.unique(z, return_inverse=True)
    cost = np.stack([np.bincount(j, weights=r, minlength=len(levels)) for r in q])[
        :, ::-1
    ]
    rem = a[:, None] - cost.cumsum(1) + cost
    f = np.clip((rem / np.maximum(cost, 1e-300)).min(0), 0, 1)
    return np.minimum.accumulate(f)[::-1][j]


def check(t, q, a):
    assert min(t) >= -1e-8 and max(t) <= 1 + 1e-8 and np.all(q @ t <= a + 2e-7)


def selftest():
    q = np.array([[0.9, 0.1], [0.1, 0.9]])
    v = np.array([0.5, 0.5])
    a = np.array([0.2, 0.2])
    assert np.allclose(lp(v, q, a)[0], a) and np.allclose(cutoff(v, q, a), a)
    try:
        check(np.ones(2), q, a)
    except AssertionError:
        pass
    else:
        raise ValueError()
    assert abs(lp(v, q[:1], a[:1])[0] @ v - 5 / 9) < 1e-7
    print("OK dual, two active constraints, tie, infeasible control, one-null oracle")


def run(path):
    rng = np.random.default_rng(731)
    with (path / "exact.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow("n F L p rep a0 a1 method success wrong fa0 fa1 w0 w1".split())
        for n in (5, 8, 11):
            y = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int16)
            for F, L in [(2, 8), (4, 4), (8, 2)]:
                for p in [0, 0.08, 0.25, 0.5]:
                    for rep in range(12):
                        u = rng.integers(2, size=(F, n))
                        x = u.repeat(L, axis=0) ^ (rng.random((F * L, n)) < p)

                        def law(x, b):
                            h = x.sum(1)[:, None] + y.sum(1)[None, :] - 2 * (x @ y.T)
                            return b**h * (1 - b) ** (n - h)

                        W = law(x, 0.09)
                        q = np.stack(
                            [
                                np.full(len(y), 2.0 ** (-n)),
                                law(u, 0.09 + 0.82 * p).mean(0),
                            ]
                        )
                        assert np.allclose(q.sum(1), 1) and np.allclose(W.sum(1), 1)
                        if p == 0.5:
                            assert np.allclose(q[0], q[1])
                        v = W.max(0) / (F * L)
                        mat = W.mean(0)
                        for a in map(
                            np.array, [(0.1, 0.01), (0.05, 0.05), (0.01, 0.1)]
                        ):
                            t, w = lp(v, q, a)
                            h, _ = lp(v, q[:1], a[:1])
                            s = cutoff(v / np.max(q / a[:, None], 0), q, a)
                            raw = cutoff(v, q, a)
                            assert h @ v + 3e-6 >= t @ v and t @ v + 3e-6 >= max(
                                s @ v, raw @ v
                            )
                            if not p:
                                assert t @ v <= 1 / L + 1e-7
                            for name, g in [
                                ("LP", t),
                                ("Root", h),
                                ("Max", s),
                                ("ML", raw),
                            ]:
                                k = 1 if name == "Root" else 2
                                check(g, q[:k], a[:k])
                                out.writerow(
                                    [
                                        n,
                                        F,
                                        L,
                                        p,
                                        rep,
                                        *a,
                                        name,
                                        v @ g,
                                        (mat - v) @ g,
                                        *list(q @ g),
                                        *(list(w) if name == "LP" else ["", ""]),
                                    ]
                                )
            f.flush()
            print("enumeration n=", n, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        selftest()
    else:
        run(Path(sys.argv[1]))

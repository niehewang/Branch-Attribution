"""Deterministic joint spectrum and exact one-level control calculations.

Run 'python src/asymptotic.py test' for toy correctness checks alone.
Run 'python src/asymptotic.py OUTDIR' to tabulate the spectra.
All logs are natural. No random draws, hardware accelerators, or network access.
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

from pathlib import Path
import csv
import itertools
import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, gammaln
from scipy.stats import binom


N_GRID = tuple(2**j for j in range(6, 17))
P_FLIP, Q_FLIP = 0.08, 0.09
SURFACE_N = 512
LOW, HIGH = 0.01, 0.05
LN2 = math.log(2.0)
SUPPORT_TOL = 1e-16


def moments(p, q):
    """One-letter mean, standard deviation and correlation of (j0,j1)."""
    r = p + q - 2 * p * q
    z, mass = [], []
    for a, b in itertools.product((0, 1), repeat=2):
        w = q if b else 1 - q
        z.append((math.log(2 * w), math.log(w / (r if a ^ b else 1 - r))))
        mass.append((p if a else 1 - p) * (q if b else 1 - q))
    z, mass = np.asarray(z), np.asarray(mass)
    mean = mass @ z
    cov = ((z - mean).T * mass) @ (z - mean)
    std = np.sqrt(np.diag(cov))
    return mean, std, float(cov[0, 1] / np.prod(std))


def truncated_binomial(n, p):
    """Bernstein interval. Tail loss before renormalization <= SUPPORT_TOL."""
    if n == 0:
        return 0, np.ones(1)
    t = math.log(2 / SUPPORT_TOL)
    radius = t / 3 + math.sqrt(t * t / 9 + 2 * n * p * (1 - p) * t)
    lo = max(0, math.floor(n * p - radius))
    hi = min(n, math.ceil(n * p + radius))
    prob = binom.pmf(np.arange(lo, hi + 1), n, p)
    total = float(prob.sum())
    if abs(total - 1) > 5e-10:
        raise ArithmeticError("binomial probability check")
    return lo, prob / total


class Spectrum:
    """K counts output flips. Given K, L counts flips from center to Y."""

    def __init__(self, n, p, q):
        self.n = n
        self.mu, self.std, self.corr = moments(p, q)
        r = p + q - 2 * p * q
        kmin, self.pk = truncated_binomial(n, q)
        ks = np.arange(kmin, kmin + len(self.pk), dtype=int)
        self.j0 = n * math.log(2 * (1 - q)) + ks * math.log(q / (1 - q))
        self.base = n * math.log((1 - q) / (1 - r)) + ks * math.log(q / (1 - q))
        self.step = math.log((1 - r) / r)
        if self.step <= 0:
            raise ValueError("requires p+q−2pq < 1/2")
        lows, rows = [], []
        for k in ks:
            start_a, a = truncated_binomial(int(k), 1 - p)
            start_b, b = truncated_binomial(n - int(k), p)
            h = np.convolve(a, b)
            if abs(h.sum() - 1) > 5e-12:
                raise ArithmeticError("conditional convolution")
            lows.append(start_a + start_b)
            rows.append(np.cumsum(h[::-1])[::-1])
        self.low = np.asarray(lows)
        self.table = np.zeros((len(rows), max(map(len, rows)) + 1))
        for j, row in enumerate(rows):
            self.table[j, : len(row)] = row
        self.ix = np.arange(len(rows))
        self.table[:, 0] = 1.0

    def tails(self, t0, t1):
        # Repair a possible single-ulp error in the continuous-to-lattice index.
        k_ok = self.j0 >= t0
        l = np.ceil((t1 - self.base) / self.step).astype(np.int64)
        l -= (self.base + (l - 1) * self.step >= t1).astype(np.int64)
        l += (self.base + l * self.step < t1).astype(np.int64)
        index = np.clip(l - self.low, 0, self.table.shape[1] - 1)
        prob1 = self.pk * self.table[self.ix, index]
        return float(prob1[k_ok].sum()), float(self.pk[k_ok].sum()), float(prob1.sum())

    def gauss(self, t0, t1):
        x, y = (np.array([t0, t1]) - self.n * self.mu) / (math.sqrt(self.n) * self.std)
        return gaussian_survival(x, y, self.corr)


def gaussian_survival(x, y, rho):
    """Deterministic one-dimensional integral, never randomized mvn.cdf."""
    if x >= 10 or y >= 10:
        return 0.0
    if x <= -10:
        return float(ndtr(-y))
    if y <= -10:
        return float(ndtr(-x))
    scale = math.sqrt(1 - rho * rho)

    def integrand(t):
        return (
            math.exp(-0.5 * t * t)
            * float(ndtr((rho * t - y) / scale))
            / math.sqrt(2 * math.pi)
        )

    val, err = quad(integrand, x, 10.0, epsabs=2e-13, epsrel=2e-13, limit=128)
    if err > 1e-10:
        raise ArithmeticError("quadrature failed tolerance check")
    return val


def log_count(v):
    """Log of floor(exp(v)), to machine precision for v>40."""
    if v < 0:
        raise ValueError("negative branch log-count")
    return math.log(math.floor(math.exp(v))) if v < 40 else float(v)


def row_for(s, f, m, b0, b1):
    n = s.n
    t0, t1 = f + m + max(b0, b1), m + b1
    half = 0.5 * math.log(n)
    u, u0, u1 = s.tails(t0, t1)
    v, v0, v1 = s.tails(t0 - half, t1 - half)
    naive = s.tails(f + m + b0 - half, t1 - half)[0]
    if not (-1e-12 <= u <= v + 1e-12 <= naive + 2e-12 <= 1 + 3e-12):
        raise ArithmeticError("inconsistent shifted or inherited tail")
    return dict(
        n=n,
        log_families=f,
        log_leaves_per_family=m,
        neglog_alpha0=b0,
        neglog_alpha1=b1,
        cut0=t0,
        cut1=t1,
        mu0=s.mu[0],
        mu1=s.mu[1],
        sd0=s.std[0],
        sd1=s.std[1],
        corr=s.corr,
        z0=(t0 - n * s.mu[0]) / (math.sqrt(n) * s.std[0]),
        z1=(t1 - n * s.mu[1]) / (math.sqrt(n) * s.std[1]),
        joint_raw=u,
        marginal0_raw=u0,
        marginal1_raw=u1,
        joint_shift=v,
        marginal0_shift=v0,
        marginal1_shift=v1,
        gaussian_raw=s.gauss(t0, t1),
        gaussian_shift=s.gauss(t0 - half, t1 - half),
        no_inheritance_shift=naive,
        independent_shift=v0 * v1,
        fail0_only=v1 - v,
        fail1_only=v0 - v,
        fail_both=1 - v0 - v1 + v,
    )


def series(s):
    n = s.n
    gap = 0.04
    for mode in ("compensated", "same_counts"):
        for face, d0, d1 in (("both", 0, 0), ("global", 0, gap), ("within", gap, 0)):
            for budget, a0, a1 in (
                ("global_tight", HIGH, LOW),
                ("sibling_tight", LOW, HIGH),
                ("tied", HIGH, HIGH),
            ):
                # In same_counts all rows use the same midpoint registration.
                design1 = (HIGH + LOW) / 2 if mode == "same_counts" else a1
                v = n * (s.mu[1] - d1 - design1)
                w = n * (s.mu[0] - d0 - HIGH) - v
                yield dict(
                    mode=mode,
                    face=face,
                    budget=budget,
                    **row_for(s, log_count(w), log_count(v), n * a0, n * a1)
                )


def surface(s):
    n = s.n
    for z0 in np.linspace(-2.0, 2.0, 41):
        for z1 in np.linspace(-2.0, 2.0, 41):
            m = n * (s.mu[1] - HIGH) + z1 * math.sqrt(n) * s.std[1]
            f = n * (s.mu[0] - HIGH) + z0 * math.sqrt(n) * s.std[0] - m
            yield dict(
                design_z0=z0,
                design_z1=z1,
                **row_for(s, log_count(f), log_count(m), n * LOW, n * HIGH)
            )


def binary_mass(n, p):
    mass = binom.pmf(np.arange(n + 1), n, p)
    if abs(mass.sum() - 1) > 5e-10:
        raise ArithmeticError("full binomial mass")
    return mass / mass.sum()


def fractional_knapsack(value, cost, alpha):
    """Input vectors sorted by nonincreasing reward/cost ratio."""
    running = np.cumsum(cost)
    j = int(np.searchsorted(running, alpha, side="right"))
    if j == len(cost):
        return float(np.sum(value))
    left = alpha - (running[j - 1] if j else 0.0)
    return float(value[:j].sum() + value[j] * max(0.0, min(1.0, left / cost[j])))


def bec_bounds(n, h, alpha):
    """BEC, fair input, retained with probability 1/2, M=2**h.

    Uses the occupied projection count averaged over random codebooks. A
    concave LP value gives an upper bound. Uniform perturbation of its dual
    gives a lower bound within 1/(2 sqrt(M)). When all occupied outputs fit
    for every codebook, both bounds give exactly the expected optimum.
    """
    k = np.arange(n + 1)
    t = binary_mass(n, 0.5)
    # theta=M/2**k. For large positive h-k the occupancy is 1 up to
    # exp(-theta), for large negative h-k the value fraction is 1 to working
    # precision. Avoid constructing the huge integers M or 2**n.
    with np.errstate(under="ignore"):
        low = h - k < -54
        high = h - k >= 6
        middle = ~(low | high)
        occ = np.ones(n + 1)
        hit = np.ones(n + 1)
        occ[low] = np.exp2((h - k[low]).astype(float))
        hit[high] = np.exp2((k[high] - h).astype(float))
        idx = middle & (k > 0)
        theta = np.exp2((h - k[idx]).astype(float))
        b = np.exp2(-k[idx].astype(float))
        correction = np.ones(theta.shape)
        moderate = b > 1e-16
        correction[moderate] = -np.log1p(-b[moderate]) / b[moderate]
        occ[idx] = -np.expm1(-theta * correction)
        hit[idx] = occ[idx] / theta
        hit[0] = math.exp2(-h)
        cost = t * occ
        value = t * hit
        bound = float(np.sum(t * np.exp2(np.minimum(0, h - k).astype(float))))
    if bound <= alpha:
        result = float(value.sum())
        return result, result, "exact", 0.0
    upper = fractional_knapsack(value[::-1], cost[::-1], alpha)
    radius = 0.5 * math.exp2(-h / 2)
    # A deterministic inequality on the theoretical mean. At very large h
    # this width is smaller than numerical roundoff. Keep the status explicit.
    return max(0.0, upper - radius), upper, "bounded", radius


def bsc_single(n, q, neglog_alpha):
    """Exact randomized Neyman-Pearson value, stable for tiny null budgets."""
    k = np.arange(n + 1)
    logcost = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) - n * LN2
    cumulative = np.logaddexp.accumulate(logcost)
    j = int(np.searchsorted(cumulative, -neglog_alpha, side="right"))
    mass = binary_mass(n, q)
    if j == n + 1:
        return 1.0
    logleft = -neglog_alpha
    if j:
        logleft += math.log(-math.expm1(cumulative[j - 1] + neglog_alpha))
    fraction = min(1.0, math.exp(logleft - logcost[j]))
    return float(mass[:j].sum() + fraction * mass[j])


def controls(n):
    h = n // 2
    k = np.arange(n + 1)
    half = 0.5 * math.log(n)
    mass = binary_mass(n, 0.5)
    erasure_j = k * LN2
    mu, std, _ = moments(P_FLIP, Q_FLIP)
    bsc_j = n * math.log(2 * (1 - Q_FLIP)) + k * math.log(Q_FLIP / (1 - Q_FLIP))
    bsc_mass = binary_mass(n, Q_FLIP)

    def output(name, log_m, b, lo, hi, status, bound_width, probs, j, mean, sd):
        cut = log_m + b
        raw = float(probs[j >= cut].sum())
        shift = float(probs[j >= cut - half].sum())
        return dict(
            n=n,
            case=name,
            log_M=log_m,
            neglog_alpha=b,
            optimum_status=status,
            opt_low=lo,
            opt_high=hi,
            width_bound=bound_width,
            tail_raw=raw,
            tail_shift=shift,
            gaussian_raw=ndtr((n * mean - cut) / (math.sqrt(n) * sd)),
            gaussian_shift=ndtr((n * mean - cut + half) / (math.sqrt(n) * sd)),
            raw_err_scaled_low=math.sqrt(n) * (raw - hi),
            raw_err_scaled_high=math.sqrt(n) * (raw - lo),
            shift_err_scaled_low=math.sqrt(n) * (shift - hi),
            shift_err_scaled_high=math.sqrt(n) * (shift - lo),
        )

    for name, alpha in (("bec_075", 0.75), ("bec_001", 0.01)):
        lo, hi, status, width = bec_bounds(n, h, alpha)
        if alpha == 0.75 and status != "exact":
            raise ArithmeticError("loose BEC control needs exact feasibility")
        yield output(
            name,
            h * LN2,
            -math.log(alpha),
            lo,
            hi,
            status,
            width,
            mass,
            erasure_j,
            LN2 / 2,
            LN2 / 2,
        )
    reverse = float(mass @ np.exp2(np.minimum(0, k - h).astype(float)))
    yield output(
        "reverse_erasure",
        0.0,
        h * LN2,
        reverse,
        reverse,
        "exact",
        0.0,
        mass,
        erasure_j,
        LN2 / 2,
        LN2 / 2,
    )
    for label, z in (("minus", -0.5), ("center", 0.0), ("plus", 0.5)):
        b = n * mu[0] + z * math.sqrt(n) * std[0]
        opt = bsc_single(n, Q_FLIP, b)
        yield output(
            "bsc_" + label,
            0.0,
            b,
            opt,
            opt,
            "exact",
            0.0,
            bsc_mass,
            bsc_j,
            mu[0],
            std[0],
        )


def self_test():
    """Exact small examples with deterministic inputs."""

    def close(a, b):
        if abs(a - b) > 2e-12:
            raise AssertionError("toy numerical check failed")

    n, p, q = 3, 0.26, 0.18
    s = Spectrum(n, p, q)
    r = p + q - 2 * p * q
    for t0, t1 in ((-0.75, 0.22), (0.37, -0.91), (-10.0, -10.0), (0.5, 10.0)):
        expected = 0.0
        for ab in itertools.product((0, 1), repeat=2 * n):
            a, b = ab[:n], ab[n:]
            w = math.prod(q if t else 1 - q for t in b)
            center = math.prod(r if i ^ j else 1 - r for i, j in zip(a, b))
            if math.log(w * 2**n) >= t0 and math.log(w / center) >= t1:
                expected += w * math.prod(p if t else 1 - p for t in a)
        close(expected, s.tails(t0, t1)[0])
    close(gaussian_survival(0.0, 0.0, 0.5), 1.0 / 3)
    close(fractional_knapsack(np.array([0.4, 0.2]), np.array([0.1, 0.2]), 0.2), 0.5)
    close(bsc_single(2, 0.25, math.log(2.0)), 0.75)
    # n=2, M=2. Enumerate all four words and four erasure masks.
    for alpha in (1.0, 0.125):
        truths = []
        for x, y in itertools.product(range(4), repeat=2):
            val, cost = [], []
            for mask in (3, 2, 1, 0):
                distinct = len({x & mask, y & mask})
                val.append(0.25 * distinct / 2)
                cost.append(0.25 * distinct / (2 ** mask.bit_count()))
            truths.append(fractional_knapsack(np.array(val), np.array(cost), alpha))
        lo, hi, _, _ = bec_bounds(2, 1, alpha)
        if not lo - 2e-12 <= np.mean(truths) <= hi + 2e-12:
            raise AssertionError("BEC toy LP bracket")
    print("toy checks passed")


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    names = ("cut_series.csv", "cut_surface.csv", "exact_controls.csv")
    if any((outdir / name).exists() for name in names):
        raise FileExistsError("refusing to overwrite a result")
    curves, grid, checks = [], [], []
    for n in N_GRID:
        print("working on block length", n, flush=True)
        s = Spectrum(n, P_FLIP, Q_FLIP)
        curves.extend(series(s))
        if n == SURFACE_N:
            grid.extend(surface(s))
        checks.extend(controls(n))
    for name, rows in zip(names, (curves, grid, checks)):
        write(outdir / name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python src/asymptotic.py test|OUTPUT_DIRECTORY")
    if sys.argv[1] == "test":
        self_test()
    else:
        main(Path(sys.argv[1]))

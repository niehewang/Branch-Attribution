"""Reconcile independently tabulated aggregates, contrasts and rank risks."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binom


def verify(folder):
    panels, paired, lp, cal = (
        pd.read_csv(folder / (f + ".csv"))
        for f in ("all_panels", "paired", "lp_settings", "calibration_size")
    )
    assert (len(panels), len(paired), len(lp), len(cal)) == (531, 25, 36, 12)
    assert panels.groupby("block").size().to_dict() == dict(
        random=132, selection=360, labels=39
    )
    for col in ("success", "wrong", "fa0", "fa1", "top1"):
        assert panels[col].between(0, 1).all(), col
    assert (panels.success + panels.wrong <= 1 + 1e-12).all()
    assert (panels.success <= panels.top1 + 1e-12).all()
    for col in ("Max", "ML"):
        gain = 100 * (lp.LP - lp[col])
        assert gain.min() > -1e-5
        np.testing.assert_allclose(gain, lp["LP_minus_" + col + "_pp"], atol=1e-10)
    assert (lp.Root + 1e-6 >= lp.LP).all()
    a = panels.query("block=='random' and n==256 and retained==4")
    b = panels.query("block=='selection' and retained==4 and alpha==0.05")
    groups = {
        "random": a.set_index("method"),
        "selection": b.query("policy=='Within'").set_index("method"),
        "probe": b.query("method=='Envelope'").set_index("policy"),
    }
    for t in paired.itertuples():
        frame = groups[t.block]
        diff = frame.loc[t.anchor, "success"] - frame.loc[t.comparator, "success"]
        np.testing.assert_allclose(
            [diff, diff - 1.96 * t.se, diff + 1.96 * t.se],
            [t.diff, t.lo, t.hi],
            atol=1e-12,
        )
        assert t.win + t.tie + t.lose == frame.loc[t.anchor, "panels"]
    np.testing.assert_allclose(
        cal.tail_at_05, binom.cdf(cal.k - 1, cal.m, 0.05), atol=1e-12
    )
    default = cal.query("m==199 and k==10").iloc[0]
    np.testing.assert_allclose(
        default[["correct", "wrong", "fa0", "fa1"]].values,
        groups["probe"]
        .loc["Within", ["success", "wrong", "fa0", "fa1"]]
        .values.astype(float),
        atol=1e-12,
    )
    print(
        "Verified 531 settings, 25 paired contrasts, 36 LP averages and 12 calibration settings."
    )
    print(
        f"Within: {default.correct:.4%}, Vote: {groups['probe'].loc['Vote','success']:.4%}"
    )


if __name__ == "__main__":
    verify(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "reference"
    )

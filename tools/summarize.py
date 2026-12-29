from pathlib import Path
import pandas as pd, numpy as np
from layout import root, out, branch


def read(prefix, part, arch):
    k = int(part if arch == "" else part[len(arch) :])
    p = root / prefix / part
    d = pd.read_csv(p / "trial.csv")
    assert len(d) == (4320 if arch else 2112)
    return d.assign(task=k, arch=arch or "base")


def load_all():
    ids = [240, 270, 325, 602, 31]
    one = pd.concat([read(branch(k), str(k), "") for k in ids])
    two = pd.concat(
        [read("selection", a + str(k), a) for a in ("tree", "relu") for k in ids]
    )
    assert (
        not (one.success + one.wrong > 1).any()
        and not (two.success + two.wrong > 1).any()
    )
    return one, two


def summarize():
    a, b = load_all()
    out.mkdir(exist_ok=True)

    def report(df, keys, title, cols=["success", "wrong", "fa0", "fa1", "top1"]):
        s = df.groupby(keys)[cols].agg(["mean", "std", "size"])
        s.columns = ["_".join(p) for p in s.columns]
        s.to_csv(out / (title + ".csv"))

    report(a, ["task", "method", "n", "retained"], "random")
    report(b, ["task", "arch", "method", "alpha", "policy", "retained"], "optimized")
    x = a.query("retained==4 and n==256")
    y = b.query("retained==4 and alpha==0.05")
    print(
        x.groupby("method")[["success", "wrong", "fa0", "fa1", "top1"]].mean().round(4)
    )
    print(
        x.pivot_table(index="task", columns="method", values="success")
        .round(4)
        .to_string()
    )
    print(
        y.query("method=='Envelope'")
        .pivot_table(index=["arch", "task"], columns="policy", values="success")
        .round(4)
        .to_string()
    )
    print(
        y.pivot_table(index=["arch", "method"], columns="policy", values="success")
        .round(4)
        .to_string()
    )
    print(
        y.query("policy=='Within'")
        .groupby("method")[["success", "wrong", "fa0", "fa1", "top1"]]
        .mean()
        .round(4)
    )
    print(
        b.query("policy=='Within' and method=='Envelope'")
        .groupby(["alpha", "retained"])[["success", "wrong", "fa0", "fa1", "top1"]]
        .mean()
        .round(4)
    )
    print(
        a.query("method=='Envelope'")
        .groupby(["n", "retained"])[["success", "wrong", "fa0", "fa1", "top1"]]
        .mean()
        .round(4)
    )
    pd.concat([x, y]).to_csv(out / "primary.csv", index=False)
    stats = []
    for name, frame, ix, axis, src in [
        ("random", x, ["task", "rep"], "method", "Envelope"),
        (
            "selection",
            y.query("policy=='Within'"),
            ["arch", "task", "rep"],
            "method",
            "Envelope",
        ),
        (
            "probe",
            y.query("method=='Envelope'"),
            ["arch", "task", "rep"],
            "policy",
            "Within",
        ),
    ]:
        t = frame.pivot(index=ix, columns=axis, values="success")
        for col in t:
            diff = t[src] - t[col]
            by = diff.groupby(level=list(range(len(ix) - 1)))
            se = np.sqrt((by.var() / by.size()).sum()) / len(by)
            stats.append(
                [
                    name,
                    src,
                    col,
                    diff.mean(),
                    se,
                    diff.mean() - 1.96 * se,
                    diff.mean() + 1.96 * se,
                    (diff > 0).sum(),
                    (diff == 0).sum(),
                    (diff < 0).sum(),
                ]
            )
    z = pd.DataFrame(
        stats, columns="block anchor comparator diff se lo hi win tie lose".split()
    )
    z.to_csv(out / "paired.csv", index=False)
    print(z.round(5).to_string(index=False))


if __name__ == "__main__":
    summarize()

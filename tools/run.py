"""Optional full CPU replication. Each branch writes to a new directory."""

import argparse, os, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", type=Path, default=root / "results")
ap.add_argument(
    "--branches",
    nargs="+",
    choices=["exact", "random", "spectrum", "selection", "labels"],
    default=["exact", "random", "spectrum", "selection", "labels"],
)
args = ap.parse_args()
out = args.out.resolve()
if out == root:
    raise SystemExit("Use a separate output directory")
env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
for k in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR", "VECLIB_MAXIMUM"):
    env[k + "_NUM_THREADS"] = "1"
env["VECLIB_MAXIMUM_THREADS"] = "1"


def call(p, *args):
    subprocess.run(
        [sys.executable, "-B", str(root / p), *map(str, args)],
        env=env,
        cwd=root,
        check=True,
    )


if {"random", "selection"}.intersection(args.branches):
    call("tools/fetch.py")
for br in args.branches:
    if (out / br).exists():
        raise SystemExit(f"Existing output at {out/br}. Choose a different directory.")
    if (
        br == "labels"
        and "selection" not in args.branches
        and not (out / "selection").is_dir()
    ):
        raise SystemExit("labels needs selection in the same output directory")
for i, name in enumerate(["exact", "models", "asymptotic", "probes", "labels"], 1):
    br = ["exact", "random", "spectrum", "selection", "labels"][i - 1]
    if br in args.branches:
        target = out / br
        target.mkdir(parents=True)
        call(f"src/{name}.py", target)

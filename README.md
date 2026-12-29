# Branch Attribution

When two models inherit the same components, agreement alone can make an unregistered sibling look like a registered version. This project studies **which version to name and when to reject**. It treats unrelated and related outsiders as distinct populations with separate false attribution budgets.

The code includes a finite linear program, discrete joint-tail calculations, model banks for five classification tasks, registry-based probe selection, and a label-only comparison. All experiments run on CPUs.

## Quick start

Use Python 3.12 in a fresh environment. Run from the repository root.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# On Windows PowerShell, use .venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/verify.py
```

These commands require no datasets. The tests solve small programs, check control votes and ties, and simulate a complete miniature panel. The verifier reconciles 531 settings, 25 paired contrasts, 36 averages over short blocks and 12 calibration settings. It checks the supplied aggregates, without training models. The expected mean correct attribution rates for Within and Vote at four retained slots and equal 5% budgets are 70.3190% and 66.4648%.

## Reproduce the experiments

1. For the binary calculations alone, run `python tools/run.py --branches exact spectrum`. The exact calculation enumerates 432 registries at three budget pairs. The spectrum calculation includes 1,681 offset pairs and two single-level controls.
2. For the classification studies, first run `python tools/fetch.py --download`. To use existing data, put the five numbered ZIP archives in `data/` and run `python tools/fetch.py` to verify them. The [dataset manifest](data/sources.json) lists the official UCI links, citations, lengths, SHA-256 values and license terms for HAR (240), Gas Sensor Array Drift (270), Sensorless Drive Diagnosis (325), Dry Bean (602) and Covertype (31). The archives are distributed by their original providers.
3. Run `python tools/run.py --branches random selection labels`. The random-probe study uses 80 registries. The selection study uses 120 fresh registries across tree and random-feature models. The label-only study reuses those panels. For a fresh run of all five computations together, use `python tools/run.py` in place of steps 1 and 3.
4. Build and verify the summaries from a complete run.

```sh
python tools/summarize.py
python tools/extra.py
python tools/calibration_summary.py results/selection results/tables/calibration_size.csv
python tools/family_summary.py results/selection results/tables/family_summary.csv
python tools/supplement.py
python tools/verify.py results/tables
```

Each computation writes to a new subdirectory of `results/`. The runner refuses to overwrite an existing experiment. The optional `--out` flag changes the output root for the runner alone. The table commands above use the default root. Allow extra time and memory for Covertype and the joint-tail grid. The runner requests single-threaded numerical libraries. Random seeds are fixed in the source. Numerical libraries, tie handling and solver versions can affect last digits. SciPy may report that the thread limit is passed through to HiGHS.

## What to compare

| Source | Computation |
| --- | --- |
| `src/exact.py` | Joint linear program, one-budget control, maximum-normalized cutoff and likelihood cutoff |
| `src/asymptotic.py` | Discrete spectrum, Gaussian approximation and one-level examples |
| `src/models.py` | Forest panels, ranking, negative controls and independent calibration |
| `src/probes.py` | Random, vote entropy, total information and within-family information |
| `src/labels.py` | Group-aware scoring when only the registered labels are available |

The CSV files in `reference/` contain aggregate statistics. Rates in `all_panels.csv` are fractions. `success` and `wrong` refer to correct and incorrect names on genuine updates. Their complement is the rejection rate. `fa0` and `fa1` refer to unrelated and related outsiders. `top1` measures ranking before rejection. `paired.csv` subtracts the comparator from the anchor, pairing on the registry. Columns ending in `_pp` are percentage points. The one-budget control ignores one constraint. The two empirical studies use different model banks, so paired comparisons stay within each study.

## Checks, citation and license

GitHub Actions runs the source and history audit, compilation, small CPU tests and reference checks on pushes and pull requests. Full data downloads and large experiments are separate. Run `python tools/audit.py` locally to check the source tree.

See [CITATION.cff](CITATION.cff) for the software citation. Record the commit used to reproduce a result and cite the individual datasets. No software license has been granted with this repository. The datasets retain their own terms. For sensitive issues, see [SECURITY.md](SECURITY.md).

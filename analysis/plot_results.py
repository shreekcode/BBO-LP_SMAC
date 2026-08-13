"""Aggregate experiment CSVs and plot the headline comparisons.

Produces, per target directory under ``results/<tag>/``:

* ``<tag>_quality_vs_walltime.png`` — incumbent cost vs wall-clock (the metric
  that matters: best value within a fixed wall-clock budget).
* ``<tag>_quality_vs_trials.png``   — incumbent cost vs number of evaluations.

Curves are mean ± std over seeds, grouped by ``method`` and batch size ``nb``.

Usage
-----
    python analysis/plot_results.py --tag cosines
    python analysis/plot_results.py --tag gsobold5
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_NAME_RE = re.compile(r"(?P<method>[a-z]+)_(?P<acq>[A-Z]+)_nb(?P<nb>\d+)_seed(?P<seed>\d+)")


def _label(method: str, nb: int) -> str:
    return "seq (nb=1)" if method == "seq" else f"{method.upper()} nb={nb}"


def load_runs(tag_dir: Path):
    """Return dict[(method, nb)] -> list of DataFrames (one per seed)."""
    runs: dict[tuple[str, int], list[pd.DataFrame]] = defaultdict(list)
    # rglob: results may be flat (results/<tag>/*.csv) or nested per-run
    # (results/<tag>/nb<..>_seed<..>/wall<..>/trial<..>/*.csv).
    for csv_path in sorted(tag_dir.rglob("*.csv")):
        m = _NAME_RE.match(csv_path.stem)
        if not m:
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        runs[(m["method"], int(m["nb"]))].append(df)
    return runs


def _resample(dfs, x_col, n_grid=200):
    """Interpolate each run's incumbent onto a common x grid; return mean/std."""
    x_max = min(df[x_col].max() for df in dfs)
    x_min = max(df[x_col].min() for df in dfs)
    if not np.isfinite(x_max) or x_max <= x_min:
        x_max = max(df[x_col].max() for df in dfs)
        x_min = min(df[x_col].min() for df in dfs)
    grid = np.linspace(x_min, x_max, n_grid)
    curves = []
    for df in dfs:
        # incumbent is monotone non-increasing -> step interpolation via searchsorted
        xs = df[x_col].to_numpy()
        ys = df["incumbent_cost"].to_numpy()
        idx = np.searchsorted(xs, grid, side="right") - 1
        idx = np.clip(idx, 0, len(ys) - 1)
        curves.append(ys[idx])
    arr = np.vstack(curves)
    return grid, arr.mean(axis=0), arr.std(axis=0)


def plot(tag_dir: Path, x_col: str, xlabel: str, out_path: Path):
    runs = load_runs(tag_dir)
    if not runs:
        print(f"no runs found in {tag_dir}")
        return
    plt.figure(figsize=(7, 5))
    for (method, nb) in sorted(runs.keys(), key=lambda k: (k[0] != "seq", k[1])):
        dfs = runs[(method, nb)]
        grid, mean, std = _resample(dfs, x_col)
        line, = plt.plot(grid, mean, label=_label(method, nb))
        plt.fill_between(grid, mean - std, mean + std, alpha=0.15, color=line.get_color())
    plt.xlabel(xlabel)
    plt.ylabel("incumbent cost (lower is better)")
    plt.title(f"{tag_dir.name}: {xlabel}")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"wrote {out_path}")


def summary_table(tag_dir: Path):
    """Print final incumbent cost (mean +/- std over seeds) per (method, nb)."""
    runs = load_runs(tag_dir)
    print(f"\n=== {tag_dir.name}: final incumbent cost (lower better) ===")
    rows = []
    for (method, nb), dfs in runs.items():
        finals = [df["incumbent_cost"].iloc[-1] for df in dfs]
        walls = [df["walltime"].iloc[-1] for df in dfs]
        rows.append((method, nb, np.mean(finals), np.std(finals), np.mean(walls), len(dfs)))
    for method, nb, mu, sd, wall, k in sorted(rows, key=lambda r: (r[0] != "seq", r[1])):
        print(f"  {_label(method, nb):14s}  cost={mu:.4f} ± {sd:.4f}   wall={wall:6.1f}s   (n={k})")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--tag", required=True, help="subdir under results/ e.g. 'cosines'")
    args = p.parse_args(argv)
    tag_dir = Path(args.results) / args.tag
    if not tag_dir.exists():
        raise SystemExit(f"{tag_dir} does not exist")
    plot(tag_dir, "walltime", "wall-clock time (s)", tag_dir / f"{args.tag}_quality_vs_walltime.png")
    plot(tag_dir, "n_trials", "number of evaluations", tag_dir / f"{args.tag}_quality_vs_trials.png")
    summary_table(tag_dir)


if __name__ == "__main__":
    main()

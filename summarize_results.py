"""Summary of one result folder of run.sh: per seed the mean over the folds, then the mean and standard deviation over
the seeds - the accuracy and SD columns of the tables in the paper. Also writes <folder>/summary.csv.

    python summarize_results.py results/breast_milp_300s
"""

import json
import sys
from pathlib import Path

import pandas as pd


def main():
    folder = Path(sys.argv[1])
    results = pd.DataFrame([json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))])
    if results.empty:
        sys.exit(f"no results in {folder}")
    per_seed = results.groupby("seed").agg(
        folds=("test_accuracy", "size"), test_accuracy=("test_accuracy", "mean"),
        train_accuracy=("train_accuracy", "mean"), rules=("n_rules_used", "mean"),
        conditions=("n_conditions", "mean"), runtime_s=("runtime_s", "mean"))
    per_seed.to_csv(folder / "summary.csv")
    print(per_seed.to_string(float_format=lambda v: f"{v:.4f}"))
    if per_seed["folds"].nunique() > 1:
        print("warning: the seeds have different numbers of finished folds")
    acc = per_seed["test_accuracy"]
    sd = f", SD over the seeds {100 * acc.std():.2f}" if len(acc) > 1 else ""
    print(f"\n{folder.name}: test accuracy {100 * acc.mean():.2f} %{sd} ({len(results)} runs: "
          f"{int(per_seed['folds'].max())} folds x {len(per_seed)} seed{'s' if len(per_seed) > 1 else ''}), "
          f"{per_seed['rules'].mean():.1f} rules with "
          f"{per_seed['conditions'].mean():.1f} conditions on average")


if __name__ == "__main__":
    main()

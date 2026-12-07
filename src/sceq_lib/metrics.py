"""Siting stability and spatial alternatives across solved weather paths."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import cfg


def summarize_siting(capacity, threshold=0.1):
    """Summarize a matrix of paths by candidate sites, in gross cumulative MW."""
    built = capacity > threshold
    overlaps = []
    for a, b in combinations(built, 2):
        union = np.count_nonzero(a | b)
        if union:
            overlaps.append(np.count_nonzero(a & b) / union)

    total_mw = capacity.sum(axis=1)
    active = capacity[total_mw > 0]
    shares = active / active.sum(axis=1, keepdims=True)
    distances = [np.abs(a - b).sum() / 2 for a, b in combinations(shares, 2)]
    mean_mw = capacity.mean(axis=0)
    return {
        "paths": len(capacity),
        "threshold_mw": threshold,
        "site_build_frequency": built.mean(axis=0).tolist(),
        "jaccard_pairs": len(overlaps),
        "mean_jaccard": float(np.mean(overlaps)) if overlaps else None,
        "spatial_distance_pairs": len(distances),
        "mean_spatial_distance": float(np.mean(distances)) if distances else None,
        "mean_hhi": float(np.mean((shares ** 2).sum(axis=1))) if len(shares) else None,
        "weighted_site_cv": (
            float(capacity.std(axis=0, ddof=1).sum() / mean_mw.sum())
            if len(capacity) > 1 and mean_mw.sum() > 0 else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--period", type=int, choices=cfg.PERIODS, default=cfg.PERIODS[-1])
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--technology", choices=("wind", "solar"), required=True)
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be finite and nonnegative")

    projects = pd.read_csv(cfg.INPUTS_TEMPLATE / "gen_info.csv")
    names = projects.loc[
        projects["gen_energy_source"].str.strip().str.lower() == args.technology,
        "GENERATION_PROJECT",
    ].tolist()
    if not names:
        parser.error(f"No candidate projects for {args.technology}")
    cases = [json.loads(file.read_text(encoding="utf-8")) for file in args.summaries]
    if len({case["path_id"] for case in cases}) != len(cases):
        parser.error("Every summary must represent a distinct path")
    if any(args.period not in {step["period"] for step in case["steps"]} for case in cases):
        parser.error("Every summary must include the requested period")
    capacity = np.array([
        [
            sum(step["new_capacity_by_project_mw"].get(name, 0.0)
                for step in case["steps"] if step["period"] <= args.period)
            for name in names
        ]
        for case in cases
    ])
    result = summarize_siting(capacity, args.threshold)
    result["site_build_frequency"] = dict(zip(names, result["site_build_frequency"]))
    result["period"] = args.period
    result["technology"] = args.technology
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

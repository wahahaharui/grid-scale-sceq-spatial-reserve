"""Roll the planning horizon forward and commit the current stage's builds."""
import logging
import time

import numpy as np

from .benders_adapter import BendersAdapter
from .config import cfg


def run_path(work_dir, path_id=0):
    started = time.perf_counter()
    path = {}
    for period in cfg.PERIODS:
        with np.load(cfg.DATA_DIR / f"path_{path_id:03d}" / f"period_{period}.npz") as arrays:
            path[period] = {key: arrays[key] for key in ("wind_cf", "solar_cf", "load")}
    ce_names = {"wind_cf": "ce_wind_cf", "solar_cf": "ce_solar_cf", "load": "ce_load"}
    baseline = {
        key: np.load(cfg.CE_BASELINE_DIR / f"{name}_1152.npy")
        for key, name in ce_names.items()
    }

    adapter = BendersAdapter(work_dir)
    builds = {}
    warm_start = None
    steps = []
    for index, period in enumerate(cfg.PERIODS):
        logging.info("Solving stage %s for path %03d", period, path_id)
        decisions, cost, info, warm_start = adapter.run_one_step(
            period, cfg.PERIODS[index:], path, builds, baseline, path_id, warm_start
        )
        if not np.isfinite(cost) or not 0 <= info["gap"] <= cfg.BENDERS_GAP_TOL:
            raise RuntimeError(f"Stage {period} failed the convergence check: {info}")
        builds[period] = decisions
        steps.append({
            "period": period,
            "wind_new_mw": sum(decisions.get(project, 0.0) for project in adapter.wind_projects),
            "solar_new_mw": sum(decisions.get(project, 0.0) for project in adapter.solar_projects),
            "storage_new_mw": sum(decisions.get(project, 0.0) for project in adapter.storage_projects),
            "new_capacity_by_project_mw": decisions,
            "solve_info": info,
        })
    return {
        "path_id": path_id,
        "gap_tolerance": cfg.BENDERS_GAP_TOL,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "steps": steps,
    }

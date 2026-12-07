"""Run the four-stage Lvliang reference planning path."""
import json
import logging
from pathlib import Path
import sys
from shutil import rmtree
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sceq_lib.config import cfg
from sceq_lib.sceq_orchestrator import run_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    work = cfg.OUTPUT_DIR / f"work_{uuid4().hex}"
    work.mkdir()
    try:
        summary = run_path(work)
        Path(work, "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        Path(work, "summary.json").replace(cfg.OUTPUT_DIR / "summary.json")
    finally:
        rmtree(work)
    print("Wrote demo_output/summary.json")


if __name__ == "__main__":
    main()

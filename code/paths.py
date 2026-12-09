"""Folder locations. Set OULAD_DIR to the folder holding the seven OULAD csv files."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("OULAD_DIR", ROOT / "data" / "OULAD"))
WORK = ROOT / "work"        # panels and caches (regenerated)
RESULTS = ROOT / "results"  # csv and txt outputs
for _d in (WORK, RESULTS):
    _d.mkdir(exist_ok=True)

"""
Shared crosswalk helpers: paths, the regulator list, and the cell splitter. The domain rule (applies())
was removed on 2026-11-21 (decision 41).

The crosswalk itself is two-hop (rec -> evidence artefact <- obligation) and lives in pipeline/evidence_flow.py.
This module once matched recs to obligations by a shared evidence_type label (the one-step crosswalk); that
matching, its outputs (crosswalk_*.csv, crosswalk_summary.md) and the core-recs and query-grid analyses built on it
were retired on 2026-11-05 (decision 29). Git history keeps them.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REGULATORS = ("ICO", "Ofcom", "FCA", "CMA", "MHRA", "Seoul FSC")
# Digital Regulation Cooperation Forum members: grouped together in figures (the forum sets no common standards)
DRCF = ("CMA", "FCA", "ICO", "Ofcom")


def split(cell: str) -> set:
    return {x.strip() for x in cell.split(";") if x.strip()}

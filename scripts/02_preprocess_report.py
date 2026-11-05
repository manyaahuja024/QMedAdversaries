"""Preprocessing statistics, leakage check, figures; saves processed float32 arrays."""
from _common import parse
from src.data.report import run_report
a, cfg = parse("Preprocessing report")
for ds in a.datasets: run_report(ds, cfg)

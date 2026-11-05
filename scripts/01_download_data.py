"""Download + verify + save the official MedMNIST data (and metadata)."""
from _common import parse
from src.data.download import download
a, cfg = parse("Download datasets")
for ds in a.datasets: download(ds, cfg, force=a.force)

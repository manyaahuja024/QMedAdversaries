import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, all_models


def parse(desc, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--profile", default="full", help="full | dev | smoke")
    ap.add_argument("--dataset", nargs="*", default=None, help="dataset(s); default from config")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--device", default=None)
    if extra: extra(ap)
    a = ap.parse_args(); cfg = load_config(a.profile)
    a.datasets = a.dataset or cfg["datasets"]; a.seed_list = a.seeds or cfg["seeds"]
    a.model_list = a.models or all_models(cfg)
    return a, cfg

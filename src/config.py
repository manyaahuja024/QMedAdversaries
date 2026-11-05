"""Configuration + path management (single source of truth)."""
import copy, os
from pathlib import Path
import yaml

ROOT = Path(os.environ.get("QMEDADV_ROOT", Path(__file__).resolve().parents[1]))


def _deep_update(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(profile="full"):
    with open(ROOT / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)
    if profile not in ("full", "default"):
        with open(ROOT / "configs" / f"{profile}.yaml") as f:
            _deep_update(cfg, yaml.safe_load(f))
    cfg["profile"] = profile
    return cfg


def all_models(cfg, include_optional=True):
    m = cfg["models"]
    out = list(m["track_a"]) + list(m["track_b"])
    if include_optional:
        out += list(m.get("optional") or [])
    return out


def track_of(name, cfg):
    return "track_a" if name in cfg["models"]["track_a"] else "track_b"


class Paths:
    """Every file location used by the project."""

    def __init__(self, cfg, dataset):
        self.cfg, self.dataset = cfg, dataset
        self.data = ROOT / "data"
        self.out = ROOT / cfg.get("output_root", ".")

    # data (shared by all profiles)
    def raw(self):            return self.data / "raw" / f"{self.dataset}.npz"
    def processed(self):      return self.data / "processed" / self.dataset
    def meta(self):           return self.data / "metadata" / f"{self.dataset}_metadata.json"
    # outputs
    def prep(self):           return self._mk(self.out / "results" / self.dataset / "preprocessing")
    def exp(self, seed, model=None):
        p = self.out / "experiments" / self.dataset / f"seed_{seed}"
        return self._mk(p / model if model else p)
    def clean(self):          return self._mk(self.out / "results" / self.dataset / "clean")
    def attacks(self, seed):  return self._mk(self.out / "results" / self.dataset / "attacks" / f"seed_{seed}")
    def transfer(self):       return self._mk(self.out / "results" / self.dataset / "transfer")
    def mech(self):           return self._mk(self.out / "results" / self.dataset / "mechanistic")
    def stats(self):          return self._mk(self.out / "results" / self.dataset / "statistics")
    def figs(self):           return self._mk(self.out / "figures" / self.dataset)
    def reports(self):        return self._mk(self.out / "reports")

    @staticmethod
    def _mk(p):
        p.mkdir(parents=True, exist_ok=True)
        return p

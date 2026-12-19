"""apply_update.py - upgrades an existing QMedAdv v2 project to the seed-first output layout (v2.1).
Run from the project root:   python apply_update.py
* backs up every file it modifies to _backup_before_update/
* edits: src/config.py, src/analysis/loaders.py, scripts/04_train.py, 06_transfer.py, 07_mechanistic.py, 08_statistics.py,
         09_figures.py, 10_make_report.py
* adds : scripts/migrate_layout.py, run_seed.ps1, run_combined.ps1
Every replacement is asserted: if a file differs from the expected v2 text the script stops and tells you which pattern failed
(it will not leave you half-patched if you run it on an untouched v2 copy; if you edited those files yourself, restore them first)."""
import os, shutil, sys
if not os.path.exists("src/config.py"): sys.exit("Run this from the project root (the folder containing src/ and scripts/).")
if "root_results" in open("src/config.py").read(): sys.exit("Already updated (src/config.py already has the new Paths).")
TARGETS = ["src/config.py", "src/analysis/loaders.py", "scripts/04_train.py", "scripts/06_transfer.py", "scripts/07_mechanistic.py",
           "scripts/08_statistics.py", "scripts/09_figures.py", "scripts/10_make_report.py"]
for t in TARGETS:
    os.makedirs(os.path.dirname("_backup_before_update/" + t), exist_ok=True); shutil.copy(t, "_backup_before_update/" + t)
print("backups written to _backup_before_update/")
# ------------------------------------------------------------------ edits (each old->new is listed below) ------------
import re
def sub(path, pairs, regex=False):
    s = open(path).read()
    for a, b in pairs:
        if regex: s, n = re.subn(a, b, s)
        else: n = s.count(a); s = s.replace(a, b)
        assert n > 0, f"{path}: pattern not found: {a[:70]}"
    open(path, "w").write(s)

s = open("src/config.py").read(); i = s.index("    # outputs")
new_paths = '''    # ---- outputs: results/<ds>/by_seed/seed_X/...  (one folder per seed, never mixed)
    #               results/<ds>/combined/...        (all seeds together)
    def root_results(self):   return self._mk(self.out / "results" / self.dataset)
    def prep(self):           return self._mk(self.out / "results" / self.dataset / "preprocessing")
    def exp(self, seed, model=None):
        p = self.out / "experiments" / self.dataset / f"seed_{seed}"
        return self._mk(p / model if model else p)
    def seed_dir(self, seed): return self._mk(self.out / "results" / self.dataset / "by_seed" / f"seed_{seed}")
    def clean_seed(self, seed):    return self._mk(self.seed_dir(seed) / "clean")
    def attacks(self, seed):       return self._mk(self.seed_dir(seed) / "attacks")
    def transfer_seed(self, seed): return self._mk(self.seed_dir(seed) / "transfer")
    def mech_seed(self, seed):     return self._mk(self.seed_dir(seed) / "mechanistic")

    @staticmethod
    def _single(seeds): return seeds is not None and len(seeds) == 1
    def scope_root(self, seeds=None):
        """one seed -> that seed's own folder; several seeds -> results/<ds>/combined"""
        return self.seed_dir(seeds[0]) if self._single(seeds) else self._mk(self.out / "results" / self.dataset / "combined")
    def stats(self, seeds=None):     return self._mk(self.scope_root(seeds) / "statistics")
    def transfer(self, seeds=None):  return self._mk(self.scope_root(seeds) / "transfer")
    def mech_agg(self, seeds=None):  return self._mk(self.scope_root(seeds) / "mechanistic")
    def clean_agg(self, seeds=None): return self._mk(self.scope_root(seeds) / "clean")
    def figs(self, seeds=None):
        sub = f"by_seed/seed_{seeds[0]}" if self._single(seeds) else "combined"
        return self._mk(self.out / "figures" / self.dataset / sub)
    def reports(self, seeds=None):
        sub = f"by_seed/seed_{seeds[0]}" if self._single(seeds) else "combined"
        return self._mk(self.out / "reports" / sub)

    @staticmethod
    def _mk(p):
        p.mkdir(parents=True, exist_ok=True)
        return p
'''
open("src/config.py", "w").write(s[:i] + new_paths)

open("src/analysis/loaders.py", "a").write('''

def load_clean(P, seeds):
    """Concatenate the per-seed clean-metric tables (each seed lives in its own folder)."""
    dfs = [pd.read_csv(P.clean_seed(s) / "clean_comparison.csv") for s in seeds if (P.clean_seed(s) / "clean_comparison.csv").exists()]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def seedfiles(P, seeds, fname):
    """Existing per-seed mechanistic files named `fname`, in seed order."""
    return [str(P.mech_seed(s) / fname) for s in seeds if (P.mech_seed(s) / fname).exists()]
''')

sub("scripts/04_train.py", [
 ('P.clean() / "environment.json"', 'P.root_results() / "environment.json"'),
 ('P.clean() / "config_used.json"', 'P.root_results() / "config_used.json"'),
 ('df.to_csv(P.clean() / f"seed_{seed}_comparison.csv", index=False)', 'df.to_csv(P.clean_seed(seed) / "clean_comparison.csv", index=False)'),
 ('P.clean() / f"clean_gate_{tr_name}_seed_{seed}.json"', 'P.clean_seed(seed) / f"clean_gate_{tr_name}.json"'),
])
s = open("scripts/04_train.py").read(); j = s.index("allcsv = []"); k = s.index('print("[done] training")')
open("scripts/04_train.py", "w").write(s[:j] + s[k:])

open("scripts/06_transfer.py", "w").write('''"""Source->target transferability matrices (sparse and PGD). One file per seed; aggregate = concat of the requested seeds."""
import numpy as np, pandas as pd, torch
from _common import parse
from src.config import Paths
from src.data.datasets import load_data
from src.analysis.transfer import compute_transfer
from src.models.registry import build_model
from src.utils.io import get_device

a, cfg = parse("Transferability")
dev = get_device(a.device)
for ds in a.datasets:
    D = load_data(ds, cfg); P = Paths(cfg, ds); K = D.n_classes; xt = D.test.x(); parts = []
    for seed in a.seed_list:
        f = P.transfer_seed(seed) / "transfer.csv"
        if f.exists() and not a.force:
            print(f"[skip] transfer {ds} seed{seed}"); parts.append(pd.read_csv(f)); continue
        loaded = {}
        for m in a.model_list:
            ck = torch.load(P.exp(seed, m) / "best.pt", map_location="cpu", weights_only=False)
            mod = build_model(m, K, seed, cfg); mod.load_state_dict(ck["state_dict"]); loaded[m] = mod.to(dev).eval()
        df = compute_transfer(P, cfg, xt, seed, a.model_list, loaded, dev); df.to_csv(f, index=False); parts.append(df)
        diag = df[(df.source == df.target) & (df.kind == "sparse")]["T"]
        print(f"[transfer] {ds} seed{seed}: rows={len(df)}  self-transfer sanity mean={diag.mean() if len(diag) else float('nan'):.3f} (must be 1.0)")
    if parts:
        pd.concat(parts).to_csv(P.transfer(a.seed_list) / "transfer_all_seeds.csv", index=False)
''')

sub("scripts/07_mechanistic.py", [
 ('out = P.mech() / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)', 'out = P.mech_seed(seed)'),
 ('tf = P.transfer() / f"transfer_seed_{seed}.csv"', 'tf = P.transfer_seed(seed) / "transfer.csv"'),
 ('P.figs() / f"explain_test', 'P.figs([seed]) / f"explain_test'),
])

sub("scripts/08_statistics.py", [
 ('P = Paths(cfg, ds); out = P.stats(); models = a.model_list', 'P = Paths(cfg, ds); out = P.stats(a.seed_list); models = a.model_list'),
 ('clean = pd.read_csv(P.clean() / "clean_all_seeds.csv"); clean = clean[clean.seed.isin(a.seed_list)]', 'from src.analysis.loaders import load_clean; clean = load_clean(P, a.seed_list)'),
])
open("scripts/08_statistics.py", "a").write('''    # ---- self-contained aggregate folder: clean metrics + concatenated mechanistic tables + which seeds were used ----
    from src.analysis.loaders import seedfiles
    from src.utils.io import save_json, load_json
    ca = P.clean_agg(a.seed_list); clean.to_csv(ca / "clean_all_seeds.csv", index=False)
    gates = [load_json(g) for s_ in a.seed_list for g in sorted(P.clean_seed(s_).glob("clean_gate_*.json"))]
    if gates: pd.DataFrame(gates).to_csv(ca / "clean_gates.csv", index=False)
    if len(a.seed_list) > 1:
        for nm in ["spatial_metrics.csv", "sensitivity_images.csv", "saliency_attack_overlap.csv", "firstorder_vs_attack_success.csv",
                   "freq_band_response.csv", "freq_single_pixel_probe.csv", "freq_sparse_perturbation_energy.csv", "cka_vs_transfer_corr.csv"]:
            fs_ = seedfiles(P, a.seed_list, nm)
            if fs_: pd.concat([pd.read_csv(f) for f in fs_], ignore_index=True).to_csv(P.mech_agg(a.seed_list) / nm, index=False)
    save_json(dict(seeds=a.seed_list, profile=cfg["profile"], models=models, dataset=ds), P.scope_root(a.seed_list) / "seeds_included.json")
''')

sub("scripts/09_figures.py", [
 ('F = P.figs(); S = P.stats();', 'F = P.figs(a.seed_list); S = P.stats(a.seed_list);'),
 ('    if (P.clean() / "clean_all_seeds.csv").exists():\n        c = pd.read_csv(P.clean() / "clean_all_seeds.csv"); c = c[c.seed.isin(a.seed_list) & c.model.isin(models)]',
  '    c = load_clean(P, a.seed_list)\n    if len(c):\n        c = c[c.model.isin(models)]'),
 ('f = P.transfer() / "transfer_all_seeds.csv"', 'f = P.transfer(a.seed_list) / "transfer_all_seeds.csv"'),
 ('from src.config import Paths, track_of', 'from src.config import Paths, track_of\nfrom src.analysis.loaders import load_clean, seedfiles'),
])
sub("scripts/09_figures.py", [(r'glob\.glob\(str\(P\.mech\(\) / "seed_\*" / "([^"]+)"\)\)', r'seedfiles(P, a.seed_list, "\1")')], regex=True)

sub("scripts/10_make_report.py", [
 ('P = Paths(cfg, ds); S = P.stats(); L = []', 'P = Paths(cfg, ds); S = P.stats(a.seed_list); L = []'),
 ('from src.utils.io import load_json', 'from src.utils.io import load_json\nfrom src.analysis.loaders import load_clean, seedfiles'),
 ('    c = P.clean() / "clean_all_seeds.csv"\n    if c.exists():\n        C = pd.read_csv(c); C = C[C.seed.isin(a.seed_list)]', '    C = load_clean(P, a.seed_list)\n    if len(C):'),
 ('gates = [load_json(f) for f in sorted(P.clean().glob("clean_gate_*.json"))]', 'gates = [load_json(f) for s_ in a.seed_list for f in sorted(P.clean_seed(s_).glob("clean_gate_*.json"))]'),
 ('f = P.transfer() / "transfer_all_seeds.csv"', 'f = P.transfer(a.seed_list) / "transfer_all_seeds.csv"'),
 ('fs_ = sorted(P.mech().glob(f"seed_*/{nm}"))', 'fs_ = seedfiles(P, a.seed_list, nm)'),
 ('f"See `{P.figs()}`', 'f"See `{P.figs(a.seed_list)}`'),
 ('out = P.reports() / f"results_{ds}.md"', 'out = P.reports(a.seed_list) / f"results_{ds}.md"'),
])
print("patched OK")

# ------------------------------------------------------------------ new files ------------
NEW = {'scripts/migrate_layout.py': '"""Move results produced by the OLD layout (type-first folders) into the NEW seed-first layout, without recomputing.\nNothing is deleted: leftovers of the old layout (old aggregate tables/figures/reports) go to an `_old_layout` folder\nand are regenerated by scripts 08-10.   Usage:  python scripts/migrate_layout.py --profile dev [--dry-run]"""\nimport re, shutil\nfrom _common import parse\nfrom src.config import Paths\n\n\ndef mv(src, dst, dry):\n    if not src.exists(): return\n    dst.parent.mkdir(parents=True, exist_ok=True)\n    print(f"  {\'(dry) \' if dry else \'\'}{src}  ->  {dst}")\n    if not dry:\n        if dst.exists():\n            print(f"    [skip] destination exists"); return\n        shutil.move(str(src), str(dst))\n\n\ndef extra(ap): ap.add_argument("--dry-run", action="store_true")\n\n\na, cfg = parse("Migrate old result layout to seed-first layout", extra)\nfor ds in a.datasets:\n    P = Paths(cfg, ds); R = P.out / "results" / ds; old = R / "_old_layout"; print(f"[migrate] {ds} under {R}")\n    seeds = sorted({int(m.group(1)) for d in ("attacks", "mechanistic") if (R / d).exists() for p in (R / d).iterdir() if (m := re.fullmatch(r"seed_(\\d+)", p.name))})\n    for s in seeds:\n        sd = R / "by_seed" / f"seed_{s}"\n        mv(R / "attacks" / f"seed_{s}", sd / "attacks", a.dry_run)\n        mv(R / "mechanistic" / f"seed_{s}", sd / "mechanistic", a.dry_run)\n        mv(R / "clean" / f"seed_{s}_comparison.csv", sd / "clean" / "clean_comparison.csv", a.dry_run)\n        mv(R / "transfer" / f"transfer_seed_{s}.csv", sd / "transfer" / "transfer.csv", a.dry_run)\n        for g in (R / "clean").glob(f"clean_gate_*_seed_{s}.json") if (R / "clean").exists() else []:\n            mv(g, sd / "clean" / g.name.replace(f"_seed_{s}", ""), a.dry_run)\n    for f in ("environment.json", "config_used.json"):\n        mv(R / "clean" / f, R / f, a.dry_run)\n    for leftover in ("statistics", "clean", "transfer", "mechanistic", "attacks"):\n        p = R / leftover\n        if p.exists(): mv(p, old / leftover, a.dry_run)\n    fig = P.out / "figures" / ds\n    if fig.exists():\n        for f in list(fig.iterdir()):\n            if f.name not in ("by_seed", "combined", "_old_layout"): mv(f, fig / "_old_layout" / f.name, a.dry_run)\n    rep = P.out / "reports"\n    if rep.exists():\n        for f in list(rep.glob("results_*.md")): mv(f, rep / "_old_layout" / f.name, a.dry_run)\n    print(f"  seeds migrated: {seeds}. Next: python scripts/08_statistics.py --profile {cfg[\'profile\']} --dataset {ds} --seeds <s> ; then 09, 10")\n', 'run_seed.ps1': '# Run the WHOLE per-seed pipeline for ONE seed (training -> attacks -> transfer -> mechanistic -> per-seed stats/figures/report).\n# Usage:  .\\run_seed.ps1 -Seed 22 -Profile full [-Dataset pneumoniamnist]\nparam([Parameter(Mandatory=$true)][int]$Seed, [string]$Profile = "full", [string]$Dataset = "pneumoniamnist")\n$ErrorActionPreference = "Stop"\nforeach ($s in "01_download_data","02_preprocess_report") { python scripts/$s.py --profile $Profile --dataset $Dataset; if ($LASTEXITCODE) { throw "$s failed" } }\nforeach ($s in "04_train","05_attacks","06_transfer","07_mechanistic","08_statistics","09_figures","10_make_report") {\n  python scripts/$s.py --profile $Profile --dataset $Dataset --seeds $Seed; if ($LASTEXITCODE) { throw "$s failed" } }\nWrite-Host "Seed $Seed finished -> results\\$Dataset\\by_seed\\seed_$Seed"\n', 'run_combined.ps1': '# After all seeds are finished: build the COMBINED statistics/figures/report (separate folder, per-seed folders untouched).\n# Usage:  .\\run_combined.ps1 -Profile full -Seeds 11,22,33,44,55 [-Dataset pneumoniamnist]\nparam([string]$Profile = "full", [int[]]$Seeds = @(11,22,33,44,55), [string]$Dataset = "pneumoniamnist")\n$ErrorActionPreference = "Stop"\npython scripts/06_transfer.py     --profile $Profile --dataset $Dataset --seeds $Seeds\nforeach ($s in "08_statistics","09_figures","10_make_report") { python scripts/$s.py --profile $Profile --dataset $Dataset --seeds $Seeds; if ($LASTEXITCODE) { throw "$s failed" } }\nWrite-Host "Combined results -> results\\$Dataset\\combined , figures\\$Dataset\\combined , reports\\combined"\n'}
for path, text in NEW.items():
    with open(path, "w", newline="\n") as f: f.write(text)
    print("added", path)
print("DONE. Next: python scripts/migrate_layout.py --profile dev --dry-run")
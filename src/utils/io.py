import json, hashlib, platform, random, sys, time
from pathlib import Path
import numpy as np


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        return super().default(o)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, cls=NpEncoder)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def env_info():
    import torch, scipy, pandas
    return dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
                torch=torch.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                cuda=torch.cuda.is_available(), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(prefer=None):
    import torch
    if prefer: return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

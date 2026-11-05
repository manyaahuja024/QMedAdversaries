import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
from src.utils.io import env_info
e = env_info(); print(json.dumps(e, indent=2))
if not e["cuda"]: print("NOTE: no GPU detected - everything runs on CPU (use --profile dev first; full runs will take long).")

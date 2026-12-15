"""Общие мелочи: корень проекта, конфиг, хеши, запись JSON."""
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def load_config(path=ROOT / "configs" / "config.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha256():
    """Хеш исходников и конфигов: проверяющий может пересчитать его по ZIP."""
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("src/*.py"), *ROOT.glob("data/*.py"), *ROOT.glob("configs/*")]):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            return {"commit": None, "dirty": None}
        dirty = subprocess.run(["git", "status", "--porcelain", "src", "configs", "data/generate.py"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return {"commit": out.stdout.strip() or None, "dirty": bool(dirty)}
    except OSError:
        return {"commit": None, "dirty": None}


def period_bounds(cfg, name):
    start = pd.Timestamp(cfg["data"]["start"])
    a, b = cfg["periods"][name]
    return start + a * DAY, start + b * DAY


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

"""Run identity, atomic artifacts and deterministic seeds."""
import hashlib
import json
import math
import os
import random
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("base", "reference", "filtered")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def rng(*parts):
    return random.Random(int(digest(parts)[:16], 16))


def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = f.name
        try:
            f.write(value)
        except BaseException:
            os.unlink(tmp)
            raise
    os.replace(tmp, path)


def write(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def config(path):
    c = read(path)
    for key in ("variants", "visible_cases", "private_cases", "attempts", "max_new_tokens",
                "max_length", "rank", "alpha", "epochs", "global_batch"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if c["variants"] > 8 or c["visible_cases"] + c["private_cases"] > 45:
        raise ValueError("Use up to 8 variants and 45 distinct cases per task")
    for key in ("temperature", "top_p", "learning_rate", "max_grad_norm"):
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f"invalid {key}")
    if c["top_p"] > 1 or not re.fullmatch(r"[0-9a-f]{40}", c["revision"]):
        raise ValueError("Use top_p <= 1 and an immutable 40-character model revision")
    rate = c["gpu_usd_per_hour"]
    if rate is not None and (not math.isfinite(rate) or rate < 0):
        raise ValueError("gpu_usd_per_hour must be null or nonnegative")
    return c


def init_run(run, c):
    splits = read(ROOT / "configs/splits.json")
    # A changed implementation or config gets its own directory.
    source = {p.name: p.read_text() for p in sorted((ROOT / "testguided").glob("*.py"))}
    manifest = {"config": c, "splits": splits, "source_sha256": digest(source)}
    path = run / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Run directory belongs to another protocol. Choose a new --run.")
    write(path, manifest)
    return splits


def require(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run the preceding stage first.")
    return read(path)

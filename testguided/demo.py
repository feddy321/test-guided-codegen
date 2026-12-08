"""Offline diagnostic on a training task using only repository-authored fixtures."""
from .common import ROOT, read
from .corpus import build
from .judge import score
from .worker import predict


def demo(run, c):
    build(run, c, read(ROOT / "configs/splits.json"))
    tasks = read(run / "data/train.json")
    task = next(t for t in tasks if t["id"] == "clip_values-01")
    hidden = read(run / "data/train-private.json")[task["id"]]
    ref = read(run / "data/train-references.json")[task["id"]]
    # Use only built-in literal fixtures in the in-process diagnostic.
    from .corpus import FAMILIES
    trusted = "def solve(x):\n    " + FAMILIES["clip_values"][2].format(k=1, p=2)
    if ref != trusted:
        raise ValueError("Reference differs from the repository fixture")
    flawed = "def solve(x):\n    if not x:\n        return [0]\n    " + FAMILIES["clip_values"][2].format(k=1, p=2)
    result = {}
    for name, code in (("reference", trusted), ("empty_input_bug", flawed)):
        result[name] = {label: score(cases, predict(code, [e["x"] for e in cases]))
                        for label, cases in (("visible", task["visible"]), ("private", hidden))}
    return {"kind": "fixture diagnostic, no language model", "task": task["id"], "results": result}

import argparse
import contextlib
import fcntl
import json
import os
import time
from pathlib import Path
from .common import ARMS, ROOT, config, init_run, read, write


def parser():
    p = argparse.ArgumentParser(description="Test-guided Python code generation")
    p.add_argument("--run", type=Path, default=Path("runs/main"))
    p.add_argument("--config", type=Path, default=ROOT/"configs/experiment.json")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("data", "demo", "sample", "prepare", "audit"):
        sub.add_parser(name)
    sub.add_parser("train").add_argument("--arm", required=True, choices=ARMS[1:])
    ev = sub.add_parser("evaluate")
    ev.add_argument("--arm", choices=ARMS, required=True)
    ev.add_argument("--world", type=int, default=1, help="worker count used to train the adapter")
    rep = sub.add_parser("report")
    rep.add_argument("--world", type=int, default=1)
    rep.add_argument("--usd-per-gpu-hour", type=float)
    return p


def dispatch(a, c, splits):
    from . import corpus, demo, experiment, report
    if a.command == "data":
        corpus.build(a.run, c, splits)
        return {s: len(splits[s])*c["variants"] for s in splits}
    if a.command == "demo":
        return demo.demo(a.run, c)
    if a.command in ("sample", "prepare", "audit"):
        return getattr(experiment, a.command)(a.run, c)
    if a.command == "train":
        from .training import train
        return train(a.run, c, a.arm)
    if a.command == "evaluate":
        return experiment.evaluate(a.run, c, a.arm, a.world)
    return report.render(a.run, c, a.world, a.usd_per_gpu_hour)


def main():
    a = parser().parse_args()
    c = config(a.config)
    rank = int(os.environ.get("RANK", "0")) if a.command == "train" else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if a.command == "train" else 1
    a.run.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        if rank == 0:
            lock = stack.enter_context((a.run / ".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Another command is writing this run.")
            splits = init_run(a.run, c)
        else:
            splits = read(ROOT/"configs/splits.json")
        stage = a.command
        if stage == "train":
            stage = f"train-{a.arm}-{world}"
        if stage == "evaluate":
            stage = "eval-base" if a.arm == "base" else f"eval-{a.arm}-{a.world}"
        timed = rank == 0 and a.command in ("train", "sample", "evaluate", "audit")
        if timed:
            import torch
            count = world if torch.cuda.is_available() else 0
            start = time.perf_counter()
        success = False
        try:
            result = dispatch(a, c, splits)
            success = True
        finally:
            if timed:
                path = a.run/"timings.json"
                events = read(path) if path.exists() else []
                events.append({"stage": stage, "seconds": time.perf_counter()-start, "gpus": count, "success": success})
                write(path, events)
        if rank == 0:
            print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

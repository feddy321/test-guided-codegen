"""Generation, blind pairing, train-only audit and one-shot held-out evaluation."""
import hashlib
import time
from .common import digest, read, require, write
from .judge import extract, image_id, judge_sets


def bind_image(run, c):
    actual = image_id(c["judge_image"])
    path = run / "judge-image.json"
    if path.exists() and read(path)["id"] != actual:
        raise ValueError("Docker image changed. Restore the recorded image or choose a fresh run.")
    write(path, {"tag": c["judge_image"], "id": actual})
    return actual


def sample(run, c):
    import torch
    from .model import base_model, device_for, generate, hardware, tokenizer
    tasks = require(run / "data/train.json")
    image = bind_image(run, c)
    dest = run / "samples"
    complete = dest / "summary.json"
    if complete.exists():
        return read(complete)
    device = device_for()
    tok, model = tokenizer(c), base_model(c, device).eval()
    rows = []
    for task in tasks:
        task_id = task["id"]
        for attempt in range(c["attempts"]):
            path = dest / f"{task_id}.{attempt}.json"
            if path.exists():
                rows.append(read(path))
                continue
            seed = int(digest([c["seed"], task_id, attempt])[:12], 16)
            torch.manual_seed(seed)
            start = time.perf_counter()
            raw, nt, np = generate(model, tok, task, c, device, sample=True)
            code = extract(raw)
            visible, = judge_sets(image, code, [task["visible"]])
            row = {"id": task_id, "attempt": attempt, "seed": seed, "raw": raw, "code": code,
                   "visible": visible, "generated_tokens": nt, "prompt_tokens": np,
                   "seconds": time.perf_counter()-start}
            write(path, row)
            rows.append(row)
        print(f"Sampled {task_id}", flush=True)
    passed = {r["id"] for r in rows if r["visible"]["passed"]}
    info = {"attempts": len(rows), "visible_passes": sum(r["visible"]["passed"] for r in rows),
            "no_visible_pass": [t["id"] for t in tasks if t["id"] not in passed],
            "seconds": sum(r["seconds"] for r in rows), "generated_tokens": sum(r["generated_tokens"] for r in rows),
            "hardware": hardware(device)}
    write(complete, info)
    return info


def rows_for(run, task, c):
    for i in range(c["attempts"]):
        yield require(run / "samples" / f"{task['id']}.{i}.json")


def encode_answer(tok, code):
    return tok.encode(code, add_special_tokens=False) + [tok.eos_token_id]


def make_pairs(tasks, refs, samples, tok, c):
    from .corpus import prompt_ids
    pairs, rejected = [], {}
    for task in tasks:
        key = task["id"]
        prompt = prompt_ids(tok, task)
        ref = encode_answer(tok, refs[key])
        if len(prompt) + len(ref) > c["max_length"]:
            rejected[key] = "reference exceeds context"
            continue
        reason = "no visible pass"
        for row in samples(task):
            if not row["visible"]["passed"]:
                continue
            answer = encode_answer(tok, row["code"])
            if len(prompt) + len(answer) > c["max_length"]:
                reason = "all passing answers exceed context"
                continue
            pairs.append({"id": key, "attempt": row["attempt"], "prompt": prompt,
                          "reference": ref, "filtered": answer, "labels": min(len(ref), len(answer))})
            break
        else:
            rejected[key] = reason
    return pairs, rejected


def prepare(run, c):
    from .model import tokenizer
    require(run / "samples/summary.json")
    tasks = require(run / "data/train.json")
    refs = require(run / "data/train-references.json")
    pairs, rejected = make_pairs(tasks, refs, lambda task: rows_for(run, task, c), tokenizer(c), c)
    if not pairs:
        raise ValueError("No matched training tasks. Inspect samples and use a new run for a revised protocol.")
    plan = {"pairs": pairs, "excluded": rejected}
    write(run / "pairs.json", plan)
    return {"matched": len(pairs), "excluded": rejected}


def audit(run, c):
    # Pair membership is frozen before opening any private train labels.
    plan = require(run / "pairs.json")
    tasks = require(run / "data/train.json")
    private = require(run / "data/train-private.json")
    image = bind_image(run, c)
    selected = {(p["id"], p["attempt"]) for p in plan["pairs"]}
    rows = []
    for task in tasks:
        for row in rows_for(run, task, c):
            if not row["visible"]["passed"]:
                continue
            key, i = task["id"], row["attempt"]
            path = run / "audit" / f"{key}.{i}.json"
            if path.exists():
                result = read(path)
            else:
                start = time.perf_counter()
                verdict, = judge_sets(image, row["code"], [private[key]])
                result = {"id": key, "attempt": i, "selected": (key, i) in selected,
                          "private": verdict, "seconds": time.perf_counter()-start}
                write(path, result)
            rows.append(result)
    write(run / "audit/summary.json", rows)
    return {"audited": len(rows), "false_positives": sum(not r["private"]["passed"] for r in rows)}


def evaluate(run, c, arm, world):
    from .model import base_model, device_for, generate, hardware, load_adapter, tokenizer
    tasks = require(run / "data/test.json")
    hidden = require(run / "data/test-private.json")
    image = bind_image(run, c)
    variant = arm if arm == "base" else f"{arm}-{world}"
    dest = run / "evaluations" / variant
    weights = None
    if arm != "base":
        checkpoint = run / "training" / variant
        require(checkpoint / "metrics.json")
        weights = hashlib.sha256((checkpoint / "adapter.safetensors").read_bytes()).hexdigest()
    identity = {"variant": variant, "weights": weights, "test_digest": digest([tasks, hidden]), "image": image}
    if (dest / "identity.json").exists() and read(dest / "identity.json") != identity:
        raise ValueError("Evaluation checkpoint or dataset changed")
    write(dest / "identity.json", identity)
    if (dest / "summary.json").exists():
        return read(dest / "summary.json")
    device = device_for()
    tok, model = tokenizer(c), base_model(c, device)
    if weights:
        load_adapter(model, checkpoint, c)
    model.eval()
    rows = []
    for task in tasks:
        key = task["id"]
        path = dest / f"{key}.json"
        if path.exists():
            rows.append(read(path))
            continue
        start = time.perf_counter()
        raw, nt, np = generate(model, tok, task, c, device, sample=False)
        code = extract(raw)
        visible, private = judge_sets(image, code, [task["visible"], hidden[key]])
        row = {"id": key, "family": task["family"], "raw": raw, "code": code, "visible": visible, "private": private,
               "seconds": time.perf_counter()-start, "generated_tokens": nt, "prompt_tokens": np}
        write(path, row)
        rows.append(row)
    info = {"variant": variant, "correct": sum(r["private"]["passed"] for r in rows), "tasks": len(rows),
            "seconds": sum(r["seconds"] for r in rows), "hardware": hardware(device),
            "families": {family: [sum(r["private"]["passed"] for r in rows if r["family"] == family),
                                  sum(r["family"] == family for r in rows)] for family in sorted({r["family"] for r in rows})}}
    write(dest / "summary.json", info)
    return info

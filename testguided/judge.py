"""Parse one response, run isolated predictions, compare strict JSON values on the host."""
import ast
import json
import re
import subprocess
import uuid
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py").read_text()


def extract(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S | re.I)
    source = (blocks[0] if blocks else text).strip()
    if len(source) > 16000:
        return ""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return ""
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "solve":
        return ""
    return source


def image_id(tag):
    try:
        p = subprocess.run(["docker", "image", "inspect", "--format={{.Id}}", tag],
                           capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("A running Docker engine is required for judging model output") from exc
    if p.returncode:
        raise RuntimeError(f"Start Docker and run 'docker pull {tag}' before the experiment")
    return p.stdout.strip()


def predictions(image, code, inputs, timeout=15):
    name = "testguided-" + uuid.uuid4().hex
    command = ["docker", "run", "--rm", "-i", "--name", name, "--network=none", "--read-only",
               "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--pids-limit=24", "--memory=160m", "--memory-swap=160m", "--cpus=1",
               "--ulimit", "cpu=4:5", "--log-driver=none", image, "python", "-I", "-B", "-c", WORKER]
    try:
        p = subprocess.run(command, input=json.dumps({"code": code, "inputs": inputs}),
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
        return [{"error": "Timeout"} for _ in inputs]
    if p.returncode in (137, 152):
        return [{"error": "ResourceLimit"} for _ in inputs]
    if p.returncode:
        raise RuntimeError(f"Docker worker failed ({p.returncode}): {p.stderr[-600:]}")
    out = json.loads(p.stdout)
    if len(out) != len(inputs):
        raise RuntimeError("Incomplete worker response")
    return out


def score(cases, outputs):
    if len(cases) != len(outputs) or not cases:
        raise ValueError("Expected a prediction for every case")
    failures = []
    for case, got in zip(cases, outputs):
        if "error" in got or json.dumps(got["value"], sort_keys=True) != json.dumps(case["y"], sort_keys=True):
            failures.append({"input": case["x"], "expected": case["y"], **got})
    return {"passed": not failures, "failed_cases": len(failures), "total_cases": len(cases),
            "first_failure": failures[0] if failures else None}


def judge_sets(image, code, groups):
    result = []
    for cases in groups:
        inputs = [case["x"] for case in cases]
        values = predictions(image, code, inputs) if code else [{"error": "FormatError"} for _ in cases]
        result.append(score(cases, values))
    return result

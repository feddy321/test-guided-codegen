"""Candidate worker. The production caller runs this module inside a disposable container."""
import ast
import builtins
import contextlib
import json
import os
import sys

NAMES = """abs all any bin bool chr dict divmod enumerate filter float frozenset int isinstance
len list map max min next ord pow range reversed round set slice sorted str sum tuple zip
ArithmeticError IndexError KeyError TypeError ValueError""".split()
SAFE_GLOBALS = {key: getattr(builtins, key) for key in NAMES}


def compile_function(code):
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected a single function definition")
    fn = tree.body[0]
    if fn.name != "solve" or fn.decorator_list:
        raise ValueError("expected solve")
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise ValueError("unsupported statement")
        if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            raise ValueError("private attribute")
        if isinstance(n, ast.Name) and n.id.startswith("__"):
            raise ValueError("private name")
    return compile(tree, "<candidate>", "exec")


def valid_result(value, depth=0):
    if depth > 5:
        return False
    if type(value) is list:
        return len(value) <= 1024 and all(valid_result(x, depth+1) for x in value)
    if type(value) is str:
        return len(value) <= 4096
    if type(value) is int:
        return value.bit_length() <= 256
    return type(value) in (bool, type(None))


def predict(code, inputs):
    try:
        program = compile_function(code)
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        return [{"error": type(exc).__name__} for _ in inputs]
    result = []
    for x in inputs:
        namespace = {"__builtins__": SAFE_GLOBALS.copy()}
        try:
            exec(program, namespace)
            value = namespace["solve"](x)
            if not valid_result(value) or len(json.dumps(value)) > 8192:
                raise ValueError("unsupported output")
            result.append({"value": value})
        except Exception as exc:
            result.append({"error": type(exc).__name__})
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        results = predict(request["code"], request["inputs"])
    json.dump(results, sys.stdout, allow_nan=False)

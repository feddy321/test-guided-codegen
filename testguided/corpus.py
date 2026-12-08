"""Procedural tasks. Family membership is fixed before variant expansion."""
import json
from .common import rng, write

# trusted, hand-written reference bodies; {k} and {p} are integer parameters
FAMILIES = {
    "shift_letters": ("text", "Shift each lowercase ASCII letter forward by {k} positions, wrapping z to a. Preserve other characters.",
        "return ''.join(chr((ord(c)-97+{k})%26+97) if 'a' <= c <= 'z' else c for c in x)"),
    "filter_mod": ("list", "Keep, in order, the integers divisible by {p}.",
        "return [v for v in x if v % {p} == 0]"),
    "count_runs": ("text", "Count the maximal runs of identical consecutive characters whose length is at least {p}.",
        "count = width = 0\nfor i, ch in enumerate(x):\n    width = width + 1 if i and ch == x[i-1] else 1\n    count += int(width == {p})\nreturn count"),
    "digit_count": ("int", "Count occurrences of decimal digit {k} in the absolute value of x. Zero has one digit.",
        "return str(abs(x)).count(str({k}))"),
    "take_stride": ("list", "Starting at index 1, return every {p}th element, preserving order.",
        "return x[1::{p}]"),
    "clip_values": ("list", "Clamp every integer to the closed interval [-{k}, {p}], preserving length and order.",
        "return [max(-{k}, min({p}, v)) for v in x]"),
    "join_chunks": ("text", "Split the string from the left into chunks of length {p}, retaining the last partial chunk. Join with '|'.",
        "return '|'.join(x[i:i+{p}] for i in range(0, len(x), {p}))"),
    "sum_below": ("list", "Sum all entries strictly below {k}, counting duplicates.",
        "return sum(v for v in x if v < {k})"),
    "suffix_count": ("int", "Return the number of trailing decimal digits of abs(x) equal to {k}. Zero is written '0'.",
        "s = str(abs(x))\nreturn len(s) - len(s.rstrip(str({k})))"),
    "rotate_list": ("list", "Rotate the list right by {k} positions, wrapping as needed. Return an empty list for an empty input.",
        "if not x:\n    return []\nr = {k} % len(x)\nreturn x[-r:] + x[:-r]"),
    "longest_streak": ("list", "Return the length of the longest consecutive sequence of entries strictly greater than {k}.",
        "best = cur = 0\nfor v in x:\n    cur = cur + 1 if v > {k} else 0\n    best = max(best, cur)\nreturn best"),
    "digits_in_base": ("int", "Return the digits of abs(x) in base {p}, most significant first, as integers. Return [0] for zero.",
        "n, digits = abs(x), []\nwhile n:\n    digits.append(n % {p})\n    n //= {p}\nreturn digits[::-1] or [0]"),
    "run_filter": ("text", "Keep the first character of every maximal run of identical characters. Keep up to {k} characters per run in total.",
        "out, n = [], 0\nfor i, c in enumerate(x):\n    n = n + 1 if i and c == x[i-1] else 1\n    if n <= {k}:\n        out.append(c)\nreturn ''.join(out)"),
    "neighbor_gap": ("list", "Return the zero-based indices i >= 1 such that abs(x[i] - x[i-1]) is at least {p}.",
        "return [i for i in range(1, len(x)) if abs(x[i]-x[i-1]) >= {p}]"),
    "replace_nth": ("text", "Replace every {p}th occurrence of lowercase 'a' with '*', counting occurrences from 1. Preserve all other characters.",
        "out, n = [], 0\nfor c in x:\n    n += int(c == 'a')\n    out.append('*' if c == 'a' and n % {p} == 0 else c)\nreturn ''.join(out)"),
}
TYPES = {"text": "a string", "list": "a list of integers", "int": "an integer"}


def reference(source):
    # Called only with templates defined in this module.
    namespace = {}
    exec(source, namespace)
    return namespace["solve"]


def inputs(kind, k, random):
    p = k + 1
    if kind == "int":
        edges = [0, k, -k, int(str(k)*4), -int("1"+str(k)*3), p**3, -(p**2-1)]
        generate = lambda: random.randint(-99999, 99999)
    elif kind == "text":
        edges = ["", "a", "z", "a"*p, "a"*k+"b"+"a"*p, "A z!", "éaa", "b"*(p+1), "aaaaaaabaaaaaa"]
        def generate():
            return "".join(random.choice("abza A!") * random.randint(1, p+1)
                           for _ in range(random.randrange(1, 6)))
    else:
        edges = [[], [k], [0], [-p, 0, p], [k, p, p, k], list(range(-p, p+1)), [k]*p]
        def generate():
            return [random.randint(-2*p, 2*p) for _ in range(random.randrange(1, 16))]
    return edges, generate


def make_cases(kind, k, seed, name, nv, nh, oracle):
    random = rng(seed, name, k)
    edges, generate = inputs(kind, k, random)
    seen = set()
    def take(stream, limit):
        out = []
        for x in stream:
            key = json.dumps(x)
            if key in seen:
                continue
            seen.add(key)
            out.append({"x": x, "y": oracle(x)})
            if len(out) == limit:
                break
        return out
    # Visible examples come from typical inputs. Private cases deliberately include boundaries.
    visible = take(iter(generate, None), nv)
    hidden = take(edges, nh)
    if len(hidden) < nh:
        hidden.extend(take(iter(generate, None), nh-len(hidden)))
    return visible, hidden


def build(run, c, splits):
    names = splits["train"] + splits["test"]
    if len(names) != len(set(names)) or set(names) != set(FAMILIES):
        raise ValueError("Each known family must appear exactly once in the split manifest")
    for split in ("train", "test"):
        tasks, private, solutions = [], {}, {}
        for name in splits[split]:
            kind, statement, body = FAMILIES[name]
            for k in range(1, c["variants"] + 1):
                task_id = f"{name}-{k:02d}"
                code = "def solve(x):\n" + "\n".join("    "+s for s in body.format(k=k, p=k+1).splitlines())
                visible, hidden = make_cases(kind, k, c["seed"], name, c["visible_cases"],
                                             c["private_cases"], reference(code))
                tasks.append({"id": task_id, "family": name, "input": TYPES[kind],
                              "statement": statement.format(k=k, p=k+1), "visible": visible})
                private[task_id] = hidden
                if split == "train":
                    solutions[task_id] = code
        write(run / "data" / f"{split}.json", tasks)
        write(run / "data" / f"{split}-private.json", private)
        if split == "train":
            write(run / "data/train-references.json", solutions)


def messages(task):
    examples = "\n".join(f"solve({e['x']!r}) == {e['y']!r}" for e in task["visible"])
    return [
        {"role": "system", "content": "Write a single pure Python function named solve(x). Return only its definition. Use built-ins. No imports, I/O or other top-level statements."},
        {"role": "user", "content": f"Input x is {task['input']}. {task['statement']}\nExamples\n{examples}"},
    ]


def prompt_ids(tok, task):
    # tokenize=False also works across versions returning a BatchEncoding by default.
    rendered = tok.apply_chat_template(messages(task), tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered, add_special_tokens=False)

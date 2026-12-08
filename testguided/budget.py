"""Deterministic task order and exact supervision masks shared by both LoRA arms."""
from .common import rng


def schedule(pairs, c):
    # Each task appears once per epoch before padding the final global batch.
    result = []
    visits = [0] * len(pairs)
    for epoch in range(c["epochs"]):
        order = list(range(len(pairs)))
        rng(c["seed"], "epoch", epoch).shuffle(order)
        pad = (-len(order)) % c["global_batch"]
        order += [order[i % len(pairs)] for i in range(pad)]
        for idx in order:
            result.append((idx, visits[idx]))
            visits[idx] += 1
    return result


def example(pair, arm, visit):
    prompt, answer, count = pair["prompt"], pair[arm], pair["labels"]
    # Rotate a contiguous (cyclic) label mask over the longer answer on later visits.
    # Full untruncated context stays available, including tokens outside the loss mask.
    start = (visit * count) % len(answer)
    labels = [-100] * len(prompt) + [v if (i-start) % len(answer) < count else -100
                                      for i, v in enumerate(answer)]
    return prompt + answer, labels

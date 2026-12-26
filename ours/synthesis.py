"""Generate bounded list problems. Model output is data, never executable code."""

import random
import re
from dataclasses import dataclass

from . import prompt

KINDS = ("slice", "lookup", "index", "difference", "filter", "minimum")


@dataclass(frozen=True)
class Problem:
    kind: str
    values: list[int]
    program: str
    answer: int

    @property
    def question(self):
        return prompt.SOLVE.format(program=self.program)


def problem(kind, values, rng):
    n = rng.randrange(2, 5)
    if kind == "slice":
        expr, answer = f"sum(x[::{n}])", sum(values[::n])
    elif kind == "lookup":
        expr, answer = f"x[{n}]", values[n]
    elif kind == "minimum":
        expr, answer = "min(x)", min(values)
    elif kind == "filter":
        expr = f"sum(i for i in x if i % {n} == 0)"
        answer = sum(i for i in values if i % n == 0)
    elif kind == "index":
        expr, answer = f"sorted(x)[-{n}]", sorted(values)[-n]
    elif kind == "difference":
        expr, answer = f"max(x) - x[-{n}]", max(values) - values[-n]
    else:
        raise ValueError("Unsupported problem type")
    return Problem(kind, values, f"x = {values}\nprint({expr})", answer)


def evaluate_set(seed, size):
    rng = random.Random(seed)
    # Disjoint value ranges keep held-out programs out of every training round.
    return [
        problem(KINDS[i % len(KINDS)], rng.sample(range(40, 80), 6), rng)
        for i in range(size)
    ]


def synthesize(policy, seed, index, parent):
    rng = random.Random(seed + index)
    kind = (
        parent["kind"] if parent else KINDS[(index + index // len(KINDS)) % len(KINDS)]
    )
    size = rng.randint(5, 8)
    feedback = (
        "Earlier attempts struggled with this list: " + str(parent["values"])
        if parent
        else "Vary the order and spacing of the numbers."
    )
    values = policy.propose(
        prompt.PROPOSE.format(kind=kind, size=size, feedback=feedback), size
    )
    if (
        len(values) != size
        or len(set(values)) != size
        or not all(type(x) is int and 1 <= x <= 39 for x in values)
    ):
        raise ValueError("Invalid synthesized operands")
    # Mutate a failed input, retaining one operand and randomizing the rest.
    if parent and parent["values"][0] not in values:
        values[0] = parent["values"][0]
    rng.shuffle(values)
    return problem(kind, values, rng)


def reward(text, target):
    text = text.strip()
    if not re.fullmatch(r"-?[0-9]{1,9}", text):
        return 0.0
    error = abs(int(text) - target)
    return 1.0 if error == 0 else 0.1 + 0.3 / (1 + error)

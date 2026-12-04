import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATES = {
    "add": ["add {}", "increase the value by {}"],
    "sub": ["subtract {}", "decrease the value by {}"],
    "neg": ["negate the value", "flip the sign"],
}


def make_example(index, start, operations, rng, pair_id=None):
    value = start
    states, steps = [], []
    for kind, k in operations:
        if kind == "add":
            value += k
        elif kind == "sub":
            value -= k
        else:
            value = -value
        value %= 10
        states.append(value)
        steps.append(rng.choice(TEMPLATES[kind]).format(k))
    return dict(id=f"debug-{index:02}", start=start, operations=operations,
                steps=steps, states=states, answer=value, pair_id=pair_id)


def main():
    rng = random.Random(354)
    ops = [("add", 3), ("neg", 0), ("add", 2), ("sub", 1)]
    first = make_example(1, 1, ops, rng, "swap-01")
    second = make_example(2, 1, [ops[1], ops[0], *ops[2:]], rng, "swap-01")
    second["steps"] = [first["steps"][1], first["steps"][0], *first["steps"][2:]]
    assert first["states"] == [4, 6, 8, 7] and second["states"] == [9, 2, 4, 3]
    rows = [first, second]
    for i in range(30):
        operations = []
        for _ in range(4 + i % 5):
            kind = rng.choice(list(TEMPLATES))
            operations.append((kind, 0 if kind == "neg" else rng.randint(1, 9)))
        rows.append(make_example(i + 3, rng.randrange(10), operations, rng))
    assert len({(r["start"], tuple(r["operations"])) for r in rows}) == 32
    path = ROOT / "debug32.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} examples to {path}")


if __name__ == "__main__":
    main()

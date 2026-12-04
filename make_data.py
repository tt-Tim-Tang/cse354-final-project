"""Build the formal and smoke-test splits using unique underlying operation sequences."""
import json
import random

from make_debug_data import ROOT, TEMPLATES, make_example

UNSEEN = {"add": "raise the result by {}", "sub": "take {} away", "neg": "reverse its sign"}
STORY = {"add": "turn clockwise {} marks", "sub": "turn counterclockwise {} marks",
         "neg": "reflect the pointer across the line through marks 0 and 5"}


def key(start, ops):
    # Subtracting k and adding 10-k are the same update on this dial.
    return start, tuple("neg" if kind == "neg" else (k if kind == "add" else -k) % 10 for kind, k in ops)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pilot_keys():
    seen = {key(r["start"], r["operations"]) for r in read_rows(ROOT / "debug32.jsonl")}
    pilot = ROOT / "debug_run" / "heldout_pilot.jsonl"
    if pilot.exists():
        meanings = {t.format(k): (kind, k) for kind, templates in TEMPLATES.items()
                    for t in templates for k in ([0] if kind == "neg" else range(1, 10))}
        for r in read_rows(pilot):
            start, steps = r["prompt"].removesuffix("; Answer:").split(". Work modulo 10. ")
            seen.add(key(int(start.removeprefix("Start at ")), [meanings[s] for s in steps.split("; ")]))
    return seen


def build(folder, seen, smoke=False):
    rng = random.Random(1000354 if smoke else 2026354)

    def draw(length, row_id):
        while True:
            start = rng.randrange(10)
            ops = []
            for _ in range(length):
                kind = rng.choice(list(TEMPLATES))
                ops.append((kind, 0 if kind == "neg" else rng.randint(1, 9)))
            signature = key(start, ops)
            if signature not in seen:
                seen.add(signature)
                r = make_example(0, start, ops, rng)
                return dict(r, id=row_id)

    train = [draw(4+i%5, f"train-{i}") for i in range(800 if smoke else 15000)]
    valid = [draw(4+i%5, f"valid-{i}") for i in range(17 if smoke else 500)]
    test = [draw(length, f"test-{length}-{i}") for length in range(4, 17)
            for i in range(1 if smoke else 200)]
    pairs = []
    for i in range(4 if smoke else 200):
        length = 4 + (i//2)%5 if i%2 == 0 else 9 + (i//2)%8
        pair_id = f"swap-{i}"
        while True:
            a = draw(length, pair_id+"-a")
            swaps = [(j, j+1) for j in range(length-2)
                     if (a["operations"][j][0] == "neg") != (a["operations"][j+1][0] == "neg")]
            rng.shuffle(swaps)
            for j, k in swaps:
                ops = a["operations"].copy()
                ops[j], ops[k] = ops[k], ops[j]
                signature = key(a["start"], ops)
                if signature in seen:
                    continue
                b = make_example(0, a["start"], ops, rng, pair_id)
                if a["answer"] == b["answer"]:
                    continue
                seen.add(signature)
                b["id"] = pair_id+"-b"
                b["steps"] = a["steps"].copy()
                b["steps"][j], b["steps"][k] = b["steps"][k], b["steps"][j]
                a["pair_id"] = pair_id
                pairs.extend([a, b])
                break
            else:
                continue
            break

    rewrites = {"unseen": [], "story": []}
    for length in range(4, 9):
        candidates = [r for r in test if len(r["steps"]) == length]
        for r in rng.sample(candidates, 1 if smoke else 40):
            for split, templates in [("unseen", UNSEEN), ("story", STORY)]:
                item = dict(r, id=split+"-"+r["id"], source_id=r["id"],
                            steps=[templates[kind].format(k) for kind,k in r["operations"]])
                if split == "story":
                    item["intro"] = (f"A circular dial has marks 0 through 9 in clockwise order. "
                                     f"The pointer starts at {r['start']}. Where does it finish?")
                rewrites[split].append(item)
    folder.mkdir(exist_ok=True)
    for split, rows in dict(train=train, valid=valid, test=test, swap=pairs, **rewrites).items():
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        print(folder.name, split, len(rows))


if __name__ == "__main__":
    used = pilot_keys()
    build(ROOT / "smoke_data", used, smoke=True)
    build(ROOT / "data", used)

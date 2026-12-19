# SPDX-License-Identifier: Apache-2.0
"""Reproduce the single-decoder comparisons from deidentified timing observations."""

import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REFERENCE = 57171
STANDARD = ("joint_queue", "retest")
PILOT = "first_trial"
FRESH = "owner_repeat"


def plans():
    def group(keys, pair):
        return {
            name + arm: ("control" if arm == "z" else "usual", pair)
            for name in keys
            for arm in "rz"
        }

    fresh = ["43r", "43z", "44z", "44r", "45z", "45r", "46r", "46z"]
    pilot = ["87r", "87z", "97r", "98r", "88z", "88r"]
    return {
        "joint_queue": {
            **group(["n" + str(i) for i in range(2, 8)], 1),
            **group(["p" + str(i) for i in range(2, 8)], 2),
        },
        "retest": {
            **group(["5" + str(i) for i in range(2, 8)], 1),
            **group(["6" + str(i) for i in range(2, 8)], 2),
        },
        PILOT: {
            k: (
                "control"
                if k.endswith("z")
                else "usual"
                if k.startswith("9")
                else "owner",
                3,
            )
            for k in pilot
        },
        FRESH: {k: ("control" if k.endswith("z") else "owner", 4) for k in fresh},
    }


def run_checks(replicas, positions, partial=False):
    assert __debug__
    catalog = plans()
    if partial:
        finished = list(
            dict.fromkeys(r["case"] for r in replicas if r["study"] == FRESH)
        )
        assert finished == list(catalog[FRESH])[: len(finished)]
        catalog[FRESH] = {c: catalog[FRESH][c] for c in finished}
    expected = {
        (c, w): (s, k, p)
        for s, cases in catalog.items()
        for c, (k, p) in cases.items()
        for w in (0, 1)
    }
    by_key = {}
    for r in replicas:
        key = r["case"], r["replica"]
        assert key not in by_key and expected[key] == (r["study"], r["kind"], r["pair"])
        assert (
            r["cold_pair_tok_s"] == REFERENCE and r["quiet"] >= 0 and r["natural"] >= 0
        )
        assert r["deliberate"] == int(r["kind"] == "owner")
        assert not (r["kind"] == "control" and r["natural"])
        by_key[key] = r
    assert expected.keys() == by_key.keys()
    seen = set()
    identity = {}
    tokens = {}
    counts = Counter()
    for x in positions:
        key = x["case"], x["replica"]
        r = by_key[key]
        assert x["cold_pair_tok_s"] == REFERENCE and x["elapsed_ns"] > 0
        assert x["lag"] in (0, 1) and x["seq"] > 0 and (key, x["seq"]) not in seen
        seen.add((key, x["seq"]))
        assert 1 <= x["request"] <= 217 and x["offset"] >= 0 and x["prefix"] > 0
        pair = x["request"], x["offset"]
        assert identity.setdefault(x["prefix"], pair) == pair
        assert (
            x["token_group"] > 0 and x["drain"] in (0, 1) and x["context"] > x["offset"]
        )
        head = r["pair"], x["replica"]
        assert tokens.setdefault(x["token_group"], head) == head
        assert x["phase"] in ("control", "neither", "first", "natural", "both")
        assert (x["phase"] == "control") == (r["kind"] == "control")
        if x["phase"] in ("both", "first"):
            assert r["deliberate"]
        if x["phase"] in ("both", "natural"):
            assert r["natural"]
        counts[key] += 1
    assert all(counts[k] == r["quiet"] for k, r in by_key.items())


def difference(group, observations, scope, left, right):
    matched = defaultdict(lambda: defaultdict(list))
    for x in observations:
        key = (x["prefix"],)
        if scope != "any_host":
            key += (x["pair"], x["replica"])
        if scope == "same_lag":
            key += (x["lag"],)
        matched[key][x["phase"]].append(x)
    pairs = [(e[left], e[right]) for e in matched.values() if e[left] and e[right]]

    def ncases(i):
        return len({r["case"] for p in pairs for r in p[i]})

    deltas = [
        median(x["elapsed_ns"] for x in a) - median(x["elapsed_ns"] for x in b)
        for a, b in pairs
    ]
    return {
        "campaign": group,
        "scope": scope,
        "left": left,
        "right": right,
        "cold_pair_tok_s": REFERENCE,
        "positions": len(pairs),
        "requests": len({a[0]["request"] for a, b in pairs}),
        "left_cases": ncases(0),
        "right_cases": ncases(1),
        "left_slower": sum(d > 0 for d in deltas),
        "median_delta_us": f"{median(deltas) / 1000:.2f}" if deltas else "",
    }


def summary(replicas, positions):
    by_key = {(r["case"], r["replica"]): r for r in replicas}
    observations = [dict(by_key[x["case"], x["replica"]], **x) for x in positions]
    pools = {
        "standard": [x for x in observations if x["study"] in STANDARD],
        "pilot": [x for x in observations if x["study"] == PILOT],
        "fresh": [x for x in observations if x["study"] == FRESH],
    }
    for campaign, pool in pools.items():
        comparisons = (
            [("neither", "control"), ("natural", "control"), ("neither", "natural")]
            if campaign == "standard"
            else [("first", "control"), ("both", "control")]
        )
        for a, b in comparisons:
            for scope in ("same_replica", "same_lag", "any_host"):
                yield difference(campaign, pool, scope, a, b)
    for campaign in ("pilot", "fresh"):
        # Sensitivity only. Borrow historical controls across deployments and host pairs.
        pool = pools[campaign] + [
            x for x in pools["standard"] if x["phase"] == "control"
        ]
        yield difference(campaign + "_extended", pool, "any_host", "first", "control")


def relaxed(replicas, positions):
    """Pair without replacement by matching current input and nearby context length."""
    info = {(r["case"], r["replica"]): r for r in replicas}

    def host_token(x):
        return x["token_group"], x["drain"], x["lag"]

    for label, studies in (
        ("standard", STANDARD),
        ("pilot", [PILOT]),
        ("fresh", [FRESH]),
    ):
        samples = [
            x for x in positions if info[x["case"], x["replica"]]["study"] in studies
        ]
        controls = defaultdict(list)
        for j, z in enumerate(samples):
            if z["phase"] == "control":
                controls[host_token(z)].append((j, z))
        phases = ("neither", "natural") if label == "standard" else ("first", "both")
        for phase in phases:
            candidates = []
            for i, g in enumerate(samples):
                if g["phase"] == phase:
                    for j, z in controls[host_token(g)]:
                        distance = abs(g["context"] - z["context"])
                        if distance <= 4096:
                            candidates.append((distance, i, j))
            used = set()
            pairs = []
            for distance, i, j in sorted(candidates):
                if i not in used and j not in used:
                    used.update((i, j))
                    pairs.append((samples[i], samples[j]))
            deltas = [g["elapsed_ns"] - z["elapsed_ns"] for g, z in pairs]
            yield {
                "campaign": label,
                "phase": phase,
                "cold_pair_tok_s": REFERENCE,
                "matches": len(pairs),
                "guard_cases": len({g["case"] for g, z in pairs}),
                "moon_cases": len({z["case"] for g, z in pairs}),
                "guard_requests": len({g["request"] for g, z in pairs}),
                "moon_requests": len({z["request"] for g, z in pairs}),
                "exact": sum(g["prefix"] == z["prefix"] for g, z in pairs),
                "guard_slower": sum(d > 0 for d in deltas),
                "median_delta_us": f"{median(deltas) / 1000:.2f}" if deltas else "",
            }


def unmatched(replicas, positions):
    for label, studies in (
        ("standard", STANDARD),
        ("pilot", [PILOT]),
        ("fresh", [FRESH]),
    ):
        cases = {r["case"] for r in replicas if r["study"] in studies}
        for phase in ("neither", "natural", "first", "both", "control"):
            by_replica = defaultdict(list)
            for row in positions:
                if row["case"] in cases and row["phase"] == phase:
                    by_replica[row["case"], row["replica"]].append(row["elapsed_ns"])
            values = [median(v) / 1000 for v in by_replica.values()]
            if values:
                yield {
                    "campaign": label,
                    "phase": phase,
                    "cold_pair_tok_s": REFERENCE,
                    "windows": len(values),
                    "cases": len({k[0] for k in by_replica}),
                    "positions": sum(map(len, by_replica.values())),
                    "median_us": f"{median(values):.2f}",
                }


def read(name):
    with (HERE / name).open() as f:
        return [
            {
                k: v if k in ("study", "case", "kind", "phase") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def compare(partial=False, emit=False):
    replicas, positions = read("replicas.csv"), read("positions.csv")
    run_checks(replicas, positions, partial)
    for f, name in (
        (summary, "matches.csv"),
        (unmatched, "unmatched.csv"),
        (relaxed, "relaxed.csv"),
    ):
        data = list(f(replicas, positions))
        stream = io.StringIO()
        out = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)
        if emit:
            (HERE / name).write_text(stream.getvalue())
        assert (HERE / name).read_bytes() == stream.getvalue().encode(), name
    print(
        f"Validated {len(replicas) // 2} replays and {len(positions)} quiet positions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    compare(parser.parse_args().partial)

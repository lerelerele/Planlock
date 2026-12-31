"""Compare a registered Windows replay against the archived E0.10 fixture, offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

from e0_map import digest
from e0_vocab_audit import compare, load, read, require


# Canonical digest of candidate03, vocab4 ranks, vocab5 ranks and vocab-report.
# The historical ZIP and a portable subset of those 18 files are equivalent.
BASELINE = "d13507b35a96aaf44de6e779b7328eec0e886029f507bf4588515a3bbbcaca77"


def original(source):
    def collect(get):
        plan = get("candidate03.json")
        traced, control = ([get(f"vocab{n}/rank{i}.json") for i in range(8)] for n in (4, 5))
        summary = get("vocab-report.json")
        require(digest([plan, traced, control, summary]) == BASELINE, "wrong E0.10 reference")
        require(compare(traced, control, plan) == summary, "legacy report mismatch")
        return plan, traced, control, summary

    if source.is_dir():
        return collect(lambda name: read(source / name))
    with zipfile.ZipFile(source) as archive:
        return collect(lambda name: json.loads(archive.read(name)))


def match_rank(old, new, recovered):
    """Allow only the new registry, event metadata and previously missing labels."""
    require({k: v for k, v in new.items() if k not in ("groups", "runs")} ==
            {k: v for k, v in old.items() if k != "runs"}, "rank metadata drift")
    require(new["runs"].keys() == old["runs"].keys(), "different steps")
    fingerprints = 0
    for step, archived in old["runs"].items():
        current = new["runs"][step]
        require(dict(current, events=[]) == dict(archived, events=[]), "training or tensor drift")
        fingerprints += sum(len(f) for f in current["params"].values())
        for a, b in zip(archived["events"], current["events"], strict=True):
            require(all(b[k] == a[k] for k in ("op", "site", "shape", "tensor_bytes")),
                    "participant sequence drift")
            if a["group"] == "unresolved":
                recovered[b["group"]] += 1
            else:
                require(a["group"] == b["group"], "existing label changed")
    return fingerprints


def replay(root, source):
    plan, old, baseline, previous = original(source)
    require(read(root / "candidate03.json") == plan, "different candidate map")
    rows, control = load(root / "vocab4"), load(root / "vocab5")
    report = compare(rows, control, plan)
    require("group_audit" in report and report["group_audit"]["unresolved"] == 0,
            "a registered replay is required")
    require(report["training"] == previous["training"] and report["recorded"] == previous["recorded"],
            "summary differs from E0.10")
    recovered = Counter()
    fingerprints = {}
    for key, before, after in (("vocab4", old, rows), ("vocab5", baseline, control)):
        fingerprints[key] = sum(match_rank(a, b, recovered) for a, b in zip(before, after, strict=True))
    require(sum(recovered.values()) == previous["groups"]["unresolved"], "incomplete recovery")
    return report, dict(scope="E0.10_WINDOWS_GLOO_REGISTERED", baseline=BASELINE,
                        rank_data=digest([plan, rows, control]), report=digest(report),
                        matched_participant_events=report["recorded"], recovered=dict(recovered),
                        matching_tensor_fingerprints=fingerprints, full_native_topology=False,
                        e0_closed=False, e6_computed=False, population_touched=False)


def verify(root, source, save=False):
    report, result = replay(root, source)
    targets = [(root / "vocab-report.json", report), (root / "vocab-replay.json", result)]
    if save:
        require(not any(p.exists() for p, _ in targets), "output already exists")
        for path, obj in targets:
            with path.open("x", encoding="utf-8") as out:
                json.dump(obj, out, indent=2, allow_nan=False)
                out.write("\n")
    for path, obj in targets:
        require(read(path) == obj, f"invalid saved result: {path.name}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with the two current runs")
    parser.add_argument("original", type=Path, help="original E0.10 ZIP or extracted reference")
    parser.add_argument("--save", action="store_true", help="create both reports in a fresh run")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.original, args.save), indent=2))

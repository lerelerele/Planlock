"""Compile candidate fingerprints from the frozen source revision. Never signs E0."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
from e0_manifest import canonical_bytes, REFERENCE_SHA
from e0_reference_extractor import external_output
from planlock_v5 import read

FIELDS = ("producer_role", "producer_placement", "transition", "consumer_placement",
          "consumer_role", "tensor_signature", "communication_group")
SUFFIX = "_seven_field_templates"
EXPECTED = {"dense_framework": 27, "moe_framework": 32, "pipeline": 2,
            "moe_dispatch": 3, "dense_activation": 6, "moe_tp_activation": 8}
TERMS = {"1", "L", "2*L", "L_moe", "2*L_moe", "L-L_moe", "2*(L-L_moe)", "P-1"}
# Sums of admitted terms that §1.7 names since the 2026-12-31 amendment.
MERGED = {"2*L+1", "2*L-L_moe"}
MANIFEST = Path(__file__).resolve().parents[1] / "e0-manifest-candidate.json"


def digest(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def template(row):
    t = {key: row[key] for key in FIELDS}
    for key in ("producer_role", "consumer_role", "transition", "communication_group"):
        if not isinstance(t[key], str) or not t[key].strip():
            raise ValueError(key)
    for key in ("producer_placement", "consumer_placement"):
        pairs = t[key]
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Repeated mesh dimension")
        t[key] = sorted(pairs)
    axes, dtype, kind = t["tensor_signature"]
    if not axes or not dtype or not kind or any(len(a) != 2 for a in axes):
        raise ValueError("Incomplete tensor signature")
    t["tensor_signature"] = [sorted(axes), dtype, kind]
    return t


def build(inv):
    if (inv["reference_sha"] != REFERENCE_SHA or inv["manifest_sha256"] != digest(read(MANIFEST))
            or inv["population_touched"] is not False):
        raise ValueError("Wrong reference, manifest or scope")
    if {k for k in inv if k.endswith(SUFFIX)} != {k+SUFFIX for k in EXPECTED}:
        raise ValueError("Unexpected template families")
    result = dict(reference_sha=REFERENCE_SHA, manifest_sha256=inv["manifest_sha256"],
                  status="CANDIDATE_ONLY", e0_closed=False, e6_computed=False,
                  pending=["runtime path reconciliation", "calibration dry run",
                           "native confirmation of merged multiplicities",
                           "final manifest and E6"], pes={})
    groups = {pe: defaultdict(list) for pe in ("PE_dense", "PE_moe")}
    for family, count in EXPECTED.items():
        rows = inv[family+SUFFIX]
        if len(rows) != count:
            raise ValueError(f"Check coverage of {family}")
        for i, row in enumerate(rows):
            pe = row["pe"]
            if family != "pipeline" and not family.startswith(pe[3:]+"_"):
                raise ValueError("Wrong configuration")
            t = template(row)
            term = row["multiplicity"].replace(" ", "")
            if not row["provenance"] or term not in TERMS | {"L_dense"}:
                raise ValueError("Missing origin or unknown multiplicity")
            groups[pe][canonical_bytes(t)].append(dict(family=family, index=i, term=term,
                                                      provenance=row["provenance"]))
    for pe, group in groups.items():
        rows = []
        counts = Counter()
        for key, sources in sorted(group.items()):
            t = json.loads(key)
            terms = sorted("L-L_moe" if s["term"] == "L_dense" else s["term"] for s in sources)
            if len(terms) == 1:
                expr = terms[0]
            elif terms in (["1","L","L"], ["1","2*L"]):
                expr = "2*L+1"
            elif terms == ["L","L-L_moe"]:
                expr = "2*L-L_moe"
            else:
                raise ValueError(f"Unreviewed collision {terms}")
            rows.append(dict(template=t, proposed=expr, in_v14=expr in TERMS | MERGED,
                             review=len(sources)>1, origins=sources))
            opaque = sum(t[x]=="Opaque" for x in ("producer_role","consumer_role"))
            counts["both_opaque"] += int(opaque == 2)
            counts["opaque_roles"] += opaque
            counts["unknown_transitions"] += int(t["transition"]=="OpaqueTransition")
            axes = t["tensor_signature"][0]
            counts["axes"] += len(axes)
            counts["unknown_axes"] += sum(a=="axis_opaque" for a,_ in axes)
            counts["invalid_shard"] += sum(p=="Shard(axis_opaque)" for side in
                ("producer_placement","consumer_placement") for _,p in t[side])
        n = len(rows)
        if sum(len(r["origins"]) for r in rows) != (34 if pe=="PE_dense" else 44):
            raise ValueError("Wrong PE counts")
        result["pes"][pe] = dict(templates=rows, provisional=dict(counts,templates=n,roles=2*n),
            fingerprint=digest([[r["template"],r["proposed"]] for r in rows]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = build(read(args.inventory))
    with external_output(args.output).open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for pe, data in report["pes"].items():
        print(pe, data["provisional"], "review", sum(r["review"] for r in data["templates"]))

"""Compile candidate fingerprints from the frozen source revision. Never signs E0."""
import argparse
import re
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
# Terms listed by v14 before the E0 amendments. ``in_v14`` keeps this meaning so
# that archived maps stay reproducible byte for byte.
TERMS = {"1", "L", "2*L", "L_moe", "2*L_moe", "L-L_moe", "2*(L-L_moe)", "P-1"}
# §1.7 sum rule (amended 2026-12-31): base terms, symbol order and the two base
# terms that keep a factored form when the total is a multiple of them.
BASE_TERMS = {"1": {"": 1}, "L": {"L": 1}, "L_moe": {"L_moe": 1},
              "L-L_moe": {"L": 1, "L_moe": -1}, "P-1": {"P": 1, "": -1}}
SYMBOLS = ("L", "L_moe", "P", "")
FACTORED = ("L-L_moe", "P-1")
_TERM = re.compile(r"(?:(\d+)\*)?(\((?:L-L_moe|P-1)\)|L-L_moe|P-1|L_moe|L_dense|L|1)$")


def polynomial(term):
    """Integer coefficients of one family term, e.g. ``2*(L-L_moe)`` or ``L_dense``."""
    match = _TERM.match(term.replace(" ", ""))
    if not match:
        raise ValueError(f"Unknown multiplicity term {term}")
    base = match.group(2).strip("()").replace("L_dense", "L-L_moe")
    return {symbol: int(match.group(1) or 1) * value for symbol, value in BASE_TERMS[base].items()}


def canonical_sum(terms):
    """Canonical multiplicity of a template that collapses the given family terms.

    The form depends only on the total: ``n*(L-L_moe)`` or ``n*(P-1)`` when the total
    is a positive multiple of that base term, otherwise the expanded linear form in the
    order L, L_moe, P, constant.
    """
    total = Counter()
    for term in terms:
        total.update(polynomial(term))
    total = {symbol: value for symbol, value in total.items() if value}
    if not total:
        raise ValueError("Empty multiplicity")
    for base in FACTORED:
        shape = BASE_TERMS[base]
        factor = total.get(next(iter(shape)), 0)
        if factor > 0 and total == {symbol: factor * value for symbol, value in shape.items()}:
            return base if factor == 1 else f"{factor}*({base})"
    text = ""
    for symbol in SYMBOLS:
        value = total.get(symbol, 0)
        if not value:
            continue
        size = abs(value)
        body = str(size) if not symbol else symbol if size == 1 else f"{size}*{symbol}"
        text += ("-" if value < 0 else "+" if text else "") + body
    if text.startswith("-"):
        raise ValueError(f"Multiplicity without a positive leading term: {text}")
    return text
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
                           "multiplicity review", "final manifest and E6"], pes={})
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
            expr = terms[0] if len(terms) == 1 else canonical_sum(terms)
            rows.append(dict(template=t, proposed=expr, in_v14=expr in TERMS,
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

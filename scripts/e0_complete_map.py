"""Complete the candidate fingerprints with the backward and loss communications.

    python scripts/e0_complete_map.py <map.json> <output.json>

``e0_map.py`` stays frozen, because archived maps must reproduce byte for byte. This
script takes its map, applies the role correction of docs/E010/INICIO-03.md and adds
what the native trace showed and no template covered. Never signs E0.

Cotangents follow one rule. The cotangent of an activation inherits the identities of
its primal (§1.6.6) and crosses the same boundary backwards: roles swap, and on each
mesh axis ``Replicate`` and ``Partial(Sum)`` swap while ``Shard`` stays. Applied to the
K/V all-gather over CP, the rule returns exactly the cotangent template that v14
already listed; ``complete`` checks it.
"""
import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from e0_map import MANIFEST, canonical_sum, digest, read
from e0_native_audit import ROLES, corrected, e6
from e0_reference_extractor import external_output
from planlock_v5 import require

DUAL_PLACEMENT = {"Replicate": "Partial(Sum)", "Partial(Sum)": "Replicate"}
DUAL_TRANSITION = {"AllGather": "ReduceScatter", "ReduceScatter": "AllGather",
                   "SendRecv": "SendRecv", "Dispatch": "Combine", "Combine": "Dispatch"}
RULES = {
    "§1.3.4": "A communication shared by operators of different roles takes the first known "
              "role in ASCII order.",
    "§1.8 Q2": "The sequence chunks of the loss collapse like microbatches.",
    "§1.8 auxiliary": "Gradient norm, token counts, logging, pipeline handshakes and "
                      "barriers generate no template. The expert bias does."}


def fork_role(*roles):
    """§1.3.4: independent of execution order; the sentinel only when nothing is known."""
    require(roles and set(roles) <= ROLES, "Roles")
    return min(set(roles) - {"Opaque"}, default="Opaque")


def cotangent(t):
    def dual(placement):
        return [[axis, DUAL_PLACEMENT.get(value, value)] for axis, value in placement]
    return dict(producer_role=t["consumer_role"], producer_placement=dual(t["consumer_placement"]),
                transition=DUAL_TRANSITION[t["transition"]],
                consumer_placement=dual(t["producer_placement"]), consumer_role=t["producer_role"],
                tensor_signature=deepcopy(t["tensor_signature"]),
                communication_group=t["communication_group"])


def with_axis(placement, axis, value):
    return [[key, value if key == axis else old] for key, old in placement]


def repair_hsdp(rows):
    """Before the dp_r all-reduce a gradient is still partial over dp_r (§1.5).

    The frozen extractor writes Replicate there in the preceding reduce-scatter, so its
    output does not match the input of the all-reduce that consumes it.
    """
    for row in rows:
        t = row["template"]
        if t["tensor_signature"][2] == "grad" and t["transition"] == "ReduceScatter":
            for side in ("producer_placement", "consumer_placement"):
                t[side] = with_axis(t[side], "dp_r", "Partial(Sum)")


def merge(rows):
    """Sum the multiplicities of rows whose seven fields became equal (§1.7)."""
    index = {}
    for row in rows:
        known = index.setdefault(digest(row["template"]), row)
        if known is not row:
            known["proposed"] = canonical_sum([known["proposed"], row["proposed"]])
            known["origins"].extend(row["origins"])
            known["review"] = True
    return list(index.values())


def complete(pe, block, dtypes):
    rows = corrected(block) if pe == "PE_moe" else deepcopy(block["templates"])
    if pe == "PE_moe":
        # The gathered MLA input feeds wq and wkv_a. The archive named the module instead.
        inputs = [row["template"] for row in rows if row["template"]["consumer_role"] == "Attention"]
        require(len(inputs) == 1, "MLA input")
        inputs[0]["consumer_role"] = fork_role("ColLinear", "TPReplicatedLinear")
        rows = merge(rows)
    if pe == "PE_dense":
        repair_hsdp(rows)
    added = []

    def add(t, term, basis):
        t["tensor_signature"][0].sort()
        for side in ("producer_placement", "consumer_placement"):
            t[side].sort()
        added.append(dict(template=t, term=term, basis=basis))

    known = [row["template"] for row in rows]
    for row in rows:
        t = row["template"]
        if t["tensor_signature"][2] != "activation":
            continue
        if t["communication_group"] == "cp":
            require(cotangent(t) in known, "The cotangent rule must reproduce the CP templates")
            continue
        add(cotangent(t), row["proposed"], "Cotangent of an activation (§1.6.6)")

    # A TP-replicated weight that sees sequence-sharded inputs has a partial TP gradient.
    for row in rows:
        t = row["template"]
        axes, _, kind = t["tensor_signature"]
        if (kind != "grad" or t["transition"] != "ReduceScatter"
                or dict(t["producer_placement"]).get("tp") != "Replicate"):
            continue
        if ["kv_latent", "Rkv"] in axes and len(axes) == 1:
            continue  # Its input cotangent is materialized first, see below.
        reduced = deepcopy(t["producer_placement"])
        add(dict(t, transition="AllReduce", producer_placement=with_axis(reduced, "tp", "Partial(Sum)"),
                 consumer_placement=reduced, communication_group="tp",
                 tensor_signature=deepcopy(t["tensor_signature"])),
            row["proposed"], "TP reduction in FSDPParam._get_grad_inner_tensor, before FSDP packs the gradient")

    batch = [[axis, "Shard(batch)"] for axis in (("dp_r", "dp_s") if pe == "PE_dense" else ("dp_s",))]
    if pe == "PE_moe":
        add(dict(producer_role="ColLinear", producer_placement=batch + [["tp", "Partial(Sum)"]],
                 transition="AllReduce", consumer_placement=batch + [["tp", "Replicate"]],
                 consumer_role="Norm", communication_group="tp",
                 tensor_signature=[[["batch", "B"], ["seq", "S"], ["kv_latent", "Rkv"]],
                                   dtypes["param"], "activation"]),
            "L", "Cotangent of the wkv_b input, made Replicate by the kv_norm backward. Seen under "
                 "NCCL; the CPU kernel reduces the kv_norm gradient instead")

    # _LossParallelCrossEntropy: max, sum of exponentials, selected log-probability.
    tokens = [[axis, "Shard(token)"] for axis in (("dp_r", "dp_s", "cp") if pe == "PE_dense" else ("dp_s",))]
    for operation, consumer, what in (("Max", "Opaque", "largest logit"),
                                      ("Sum", "Opaque", "softmax denominator"),
                                      ("Sum", "LossReduction", "log-probability of the label")):
        add(dict(producer_role="Opaque", producer_placement=tokens + [["tp", f"Partial({operation})"]],
                 transition="AllReduce", consumer_placement=tokens + [["tp", "Replicate"]],
                 consumer_role=consumer, communication_group="tp",
                 tensor_signature=[[["token", "B*S"], ["axis_opaque", "1"]], "f32", "activation"]),
            "1", f"torchtitan/components/loss.py::_LossParallelCrossEntropy, {what}; its chunks collapse (§1.8 Q2)")

    if pe == "PE_moe":
        # _update_expert_bias reduces the accumulated counts over TP, one call per layer (the
        # halving for recomputation forces it), and then over the data ranks. The second call
        # stacks the layers of a stage; like an FSDP buffer it is decomposed by layer.
        def counts(data, tp):
            return [["dp_s", data], ["tp", tp]]
        for producer, group, source, target in (
                ("Router", "tp", counts("Partial(Sum)", "Partial(Sum)"), counts("Partial(Sum)", "Replicate")),
                ("Opaque", "dp_s", counts("Partial(Sum)", "Replicate"), counts("Replicate", "Replicate"))):
            add(dict(producer_role=producer, producer_placement=source, transition="AllReduce",
                     consumer_placement=target, consumer_role="Opaque", communication_group=group,
                     tensor_signature=[[["expert", "E"]], "f32", "control_metadata"]),
                "L_moe", "torchtitan/components/optimizer.py::_update_expert_bias")

    index = {digest(row["template"]): row for row in rows}
    for item in added:
        key = digest(item["template"])
        origin = dict(family="backward_and_loss", term=item["term"], provenance=[item["basis"]])
        if key in index:
            row = index[key]
            row["proposed"] = canonical_sum([row["proposed"], item["term"]])
            row["origins"].append(origin)
            row["review"] = True
        else:
            row = index[key] = dict(template=item["template"], proposed=item["term"], review=True,
                                    origins=[origin])
            rows.append(row)
    for row in rows:
        row.pop("in_v14", None)
    rows.sort(key=lambda row: json.dumps(row["template"], sort_keys=True))
    return dict(templates=rows, count=len(rows), provisional_e6=e6([row["template"] for row in rows]),
                transitions=dict(sorted(Counter(row["template"]["transition"] for row in rows).items())),
                fingerprint=digest([[row["template"], row["proposed"]] for row in rows]))


def build(candidate):
    manifest = read(MANIFEST)
    require(candidate["manifest_sha256"] == digest(manifest), "Wrong manifest")
    return dict(reference_sha=candidate["reference_sha"], manifest_sha256=candidate["manifest_sha256"],
                status="COMPLETE_CANDIDATE", e0_closed=False, e6_computed=False,
                base_fingerprints={pe: block["fingerprint"] for pe, block in candidate["pes"].items()},
                rules_applied=RULES,
                pes={pe: complete(pe, block, manifest["pes"][pe]["dtype_classes"])
                     for pe, block in candidate["pes"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = build(read(args.map))
    with external_output(args.output).open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    for name, block in report["pes"].items():
        print(name, block["count"], block["provisional_e6"], block["transitions"])

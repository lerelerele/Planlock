"""Compare every call of a schema 3 trace with the complete candidate map. Pure Python.

    python scripts/e0_template_reconcile.py <trace-folder> <complete-map.json> [output.json]

Each call becomes an observed key (group, transition, roles, TP or EP placements, logical
shape) and a site (parameter, module, pipeline edge or source line). The number of
distinct sites of a key must equal the multiplicity of the template with that key.
Microbatches, recomputation and loss chunks therefore collapse on their own, and only the
auxiliary calls listed in §1.8 are set aside. Nothing is
forced to match: differences are listed. The result never closes E0.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from e0_map import MANIFEST, REFERENCE_SHA, digest, read
from e0_native_trace import audit
from planlock_v5 import require

GROUPS = {"fsdp": {"PE_dense": "product(dp_s,cp)", "PE_moe": "dp_s"}, "dp_replicate": "dp_r"}
TRANSITIONS = {"all_gather": "AllGather", "reduce_scatter": "ReduceScatter", "all_reduce": "AllReduce"}
PLACEMENTS = {"R": "Replicate", "S(1)": "Shard(seq)", "P(sum)": "Partial(Sum)"}
# Module that issues a forward TP call -> producer and consumer roles, by model.
INPUT = {"PE_dense": {"attention": ("Norm", "ColLinear"), "feed_forward": ("Norm", "ColLinear")},
         "PE_moe": {"attention": ("Norm", "ColLinear"), "feed_forward": ("Norm", "ColLinear"),
                    "moe.shared_experts": ("Norm", "ColLinear")}}
OUTPUT = {"attention.wo": ("RowLinear", "Opaque"), "feed_forward.w2": ("RowLinear", "Opaque"),
          "moe.shared_experts.w2": ("RowLinear", "Opaque"), "tok_embeddings": ("Embedding", "Norm"),
          "norm": ("Norm", "LMHead")}


def clean(name):
    return (name or "").replace("_checkpoint_wrapped_module.", "")


def local(name):
    return re.sub(r"^layers\.\d+\.", "", clean(name))


def parameter_role(name, pe):
    part = local(name).removesuffix(".weight")
    if "routed_experts" in part:
        return "GroupedGEMM"
    if part.startswith("moe.router"):
        return "Router"
    if part in ("tok_embeddings", "lm_head"):
        return {"tok_embeddings": "Embedding", "lm_head": "LMHead"}[part]
    if part.endswith("norm"):
        return "Norm"
    last = part.rsplit(".", 1)[-1]
    roles = {"w1": "ColLinear", "w3": "ColLinear", "w2": "RowLinear", "wo": "RowLinear",
             "qkv_linear": "ColLinear", "wqkv": "ColLinear", "wq": "ColLinear", "wkv_b": "ColLinear",
             "wkv_a": "TPReplicatedLinear"}
    return roles.get(last, f"UNKNOWN:{part}")


def auxiliary(event):
    sites = " ".join(event["sites"])
    for mark, name in (("clip_grad_norm", "gradient norm"), ("_dist_reduce", "token count and logging")):
        if mark in sites:
            return name
    if event["op"] == "barrier":
        return "barrier"
    if event["group"] == "pp" and event["dtypes"][0] in ("int32", "int64", "uint8"):
        return "pipeline handshake"
    return None


def expert_bias(event, stage, seen):
    """Pairs for the expert counts. They carry no module, so layers are numbered by stage."""
    axes = event["group"].split("+")
    if axes == ["tp"]:
        seen["tp"] += 1
        yield (("tp", "AllReduce", "Router", "Opaque", "Partial(Sum)", "Replicate", tuple(event["shapes"][0])),
               f"stage {stage} layer {seen['tp']}")
    elif axes == ["loss"]:
        layers, *shape = event["shapes"][0]
        for layer in range(1, layers + 1):
            yield (("dp_s", "AllReduce", "Opaque", "Opaque", "Partial(Sum)", "Replicate", tuple(shape)),
                   f"stage {stage} layer {layer}")
    else:
        yield (event["group"], "UNKNOWN", event["op"], "expert bias"), str(event["index"])


def observe(event, pe, shape):
    """Every (key, site) pair of one call. One FSDP buffer yields one pair per parameter."""
    group, op, sites = event["group"], event["op"], " ".join(event["sites"])
    group = GROUPS.get(group, group)
    group = group[pe] if isinstance(group, dict) else group
    module, backward = clean(event["module"]), event["backward"]
    if event.get("parameters"):
        transition = TRANSITIONS[op]
        for parameter in event["parameters"]:
            role = parameter_role(parameter["name"], pe)
            roles = ("OptimizerUpdate", role) if op == "all_gather" else (role, "OptimizerUpdate")
            kind = "param" if op == "all_gather" else "grad"
            yield (group, transition, *roles, kind, tuple(sorted(parameter["shape"]))), clean(parameter["name"])
        return
    if group == "pp" and event.get("edge"):
        edge = event["edge"]
        if edge["end"] == "send":
            forward = edge["direction"] == "activation"
            low = edge["stage"] if forward else edge["stage"] - 1
            yield ("pp", "SendRecv", *(("Opaque", "Norm") if forward else ("Norm", "Opaque")),
                   "activation", tuple(event["shapes"][0])), f"edge {low}-{low + 1}"
        return
    if "components/loss.py" in sites and op == "all_reduce":
        line = next(int(s.split(":")[1]) for s in event["sites"] if "components/loss.py" in s)
        yield ("tp", "AllReduce", "loss", event["reduction"].capitalize()), f"loss.py:{line}"
        return
    if group == "ep" and op == "all_to_all":
        if event["dtypes"][0] == "int64":
            yield ("ep", "AllToAll", "Router", "Dispatch"), module
        elif backward is None:
            dispatch = "_dispatch_token_exchange" in sites
            yield (("ep", "Dispatch", "Dispatch", "GroupedGEMM") if dispatch
                   else ("ep", "Combine", "GroupedGEMM", "Combine")), module
        else:
            # Dispatch and combine leave the same kind of node; both sites are required.
            yield ("ep", "backward pair"), module
        return
    if group == "cp":
        yield ("cp", TRANSITIONS[op], "Attention", "Attention"), module
        return
    move = event.get("redistribution")
    if group == "tp" and move and move["mesh"] == ["tp"]:
        source, target = (PLACEMENTS.get(move[side][0], move[side][0]) for side in ("source", "target"))
        part = local(event["module"])
        table = OUTPUT if part in OUTPUT else INPUT[pe]
        roles = table.get(part)
        if roles is None and op == "all_reduce" and move["shape"][-1] != shape[-1]:
            roles = ("Norm", "ColLinear")  # wkv_b input; its cotangent is what is reduced
            backward = backward or "implicit"
            part = "kv_norm"
        if roles is None:
            yield ("tp", "UNKNOWN", part, op), module
            return
        roles = roles[::-1] if backward else roles
        yield ("tp", TRANSITIONS[op], *roles, source, target, tuple(move["shape"])), module or str(event["index"])
        return
    yield (group, "UNKNOWN", op, module), str(event["index"])


def number(expression, symbols):
    require(re.fullmatch(r"[A-Za-z0-9_+*() -]+", expression), "Expression")
    return eval(expression, {"__builtins__": {}}, dict(symbols))  # noqa: S307  checked above


def template_key(t, symbols):
    axes, _, kind = t["tensor_signature"]
    source, target = dict(t["producer_placement"]), dict(t["consumer_placement"])
    group, base = t["communication_group"], (t["transition"], t["producer_role"], t["consumer_role"])
    if kind in ("param", "grad"):
        shape = []
        for axis, expression in axes:
            size = number(expression, symbols)
            split = any(source.get(mesh) == f"Shard({axis})" for mesh in ("tp", "ep"))
            shape.append(size // 2 if split else size)
        return (group, *base, kind, tuple(sorted(shape)))
    if group == "tp" and base[1:] in (("Opaque", "Opaque"), ("Opaque", "LossReduction")):
        return ("tp", "AllReduce", "loss", source["tp"][8:-1])
    order = {axis: i for i, axis in enumerate(("batch", "seq"))}
    if group in ("ep", "cp"):
        return (group, *base)
    shape = tuple(number(e, symbols) for _, e in sorted(axes, key=lambda a: order.get(a[0], 9)))
    if group == "pp":  # The wire carries the TP-local sequence.
        return (group, *base, kind, (shape[0], shape[1] // 2, shape[2]))
    return (group, *base, source[group], target[group], shape)


def reconcile(folder, complete):
    folder = Path(folder)
    summary = audit(folder)
    require(summary["status"] != "INCOMPLETE", f"Trace problems: {summary['problems']}")
    require(summary["reference_sha"] == REFERENCE_SHA == complete["reference_sha"], "Reference")
    manifest = read(MANIFEST)
    require(summary["manifest_sha256"] == digest(manifest) == complete["manifest_sha256"], "Manifest")
    pe = summary["pe"]
    symbols = dict(manifest["pes"][pe]["simbolos"])
    symbols["L_moe"] = symbols["L"] - 1 if pe == "PE_moe" else 0
    ranks = [json.loads((folder / f"rank{i}.json").read_text(encoding="utf8"))
             for i in range(summary["world_size"])]
    residual = next(e["redistribution"]["shape"] for rank in ranks for e in rank["events"]
                    if e["step"] is not None and clean(e["module"]) == "tok_embeddings" and e.get("redistribution"))
    symbols["B"], symbols["S"] = residual[:2]  # Local to the batch and context ranks.
    observed, calls, skipped = defaultdict(set), Counter(), Counter()
    per_module = [defaultdict(Counter) for _ in ranks]
    for rank, (data, modules) in enumerate(zip(ranks, per_module)):
        stage = next(g["members"].index(rank) for g in data["groups"].values() if "pp" in g["labels"])
        seen = Counter()
        for event in data["events"]:
            if event["step"] is None:
                continue
            name = auxiliary(event)
            if name:
                skipped[name] += 1
                continue
            bias = any("_update_expert_bias" in site for site in event["sites"])
            for key, site in expert_bias(event, stage, seen) if bias else observe(event, pe, residual):
                observed[key].add(site)
                calls[key] += 1
                modules[key][site] += 1
    # K and V share one module, as do the cotangents of dispatch and combine: count
    # calls per pass of that module instead of modules.
    counts = {key: len(sites) for key, sites in observed.items()}
    for key in [k for k in observed if k[0] == "cp" or k == ("ep", "backward pair")]:
        ratios = set()
        for modules in per_module:
            for site, n in modules[key].items():
                layer = site.split(".")[1]
                passes = sum(n2 for other, sites in modules.items() if other[0] == "tp" and len(other) == 7
                             and other[1] == ("ReduceScatter" if key[1] != "AllGather" else "AllGather")
                             and other[4:6] == (("Partial(Sum)", "Shard(seq)") if key[1] != "AllGather"
                                                else ("Shard(seq)", "Replicate"))
                             and other[2] == ("ColLinear" if pe == "PE_dense" or key[0] == "ep" else "Attention"
                                              ) * (key[1] != "AllGather") + "Norm" * (key[1] == "AllGather")
                             for s, n2 in sites.items() if s.split(".")[:2] == ["layers", layer]
                             and local(s) in (("attention",) if key[0] == "cp" else ("moe.shared_experts",)))
                ratios.add(n / passes if passes else None)
        require(ratios == {2.0}, f"{key} calls per pass {ratios}")
        counts[key] *= 2
    if ("ep", "backward pair") in counts:
        pair = counts.pop(("ep", "backward pair")) // 2
        counts["ep", "Combine", "GroupedGEMM", "Dispatch"] = pair
        counts["ep", "Dispatch", "Combine", "GroupedGEMM"] = pair
    expected = Counter()
    for row in complete["pes"][pe]["templates"]:
        expected[template_key(row["template"], symbols)] += number(row["proposed"], symbols)
    matched = sorted(map(str, (k for k in expected if counts.get(k) == expected[k])))
    different = [dict(key=list(k), map=expected.get(k, 0), trace=counts.get(k, 0))
                 for k in sorted(set(expected) | set(counts), key=str) if expected.get(k, 0) != counts.get(k, 0)]
    return dict(status="ALL_TEMPLATES_MATCH" if not different else "DIFFERENCES", pe=pe,
                trace_status=summary["status"], world_size=summary["world_size"], e0_closed=False,
                e6_computed=False, map_fingerprint=complete["pes"][pe]["fingerprint"],
                planlock_sha=summary["planlock_sha"], templates=complete["pes"][pe]["count"],
                keys=len(expected), keys_matched=len(matched), matched=matched, differences=different,
                calls_compared=sum(calls.values()), auxiliary=dict(sorted(skipped.items())),
                rank_files_sha256=summary["rank_files_sha256"])


if __name__ == "__main__":
    report = reconcile(sys.argv[1], read(Path(sys.argv[2])))
    text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text, encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("matched", "rank_files_sha256")}, indent=1))

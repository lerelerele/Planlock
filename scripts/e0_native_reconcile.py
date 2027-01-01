"""Reconcile the PE_moe candidate map with a native NCCL trace. Pure Python.

    python scripts/e0_native_reconcile.py <trace-folder> <map.json> [output.json]

Microbatches and recomputation collapse as §1.8 (Q2, Q3) requires. FSDP packs the
parameters of a unit into one buffer, so parameter and gradient templates are checked
jointly, by exact buffer size. Every call inside the step is either assigned to map
templates or reported as an uncovered family. The result never closes E0.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from e0_map import MANIFEST, REFERENCE_SHA, digest, read
from e0_native_audit import ROLES, corrected
from planlock_v5 import require

# One TP or EP call per letter: g all-gather, r reduce-scatter, a all-to-all.
MOE, DENSE = "graaagr", "grgr"
STAGES = {0: dict(forward="r" + DENSE + 2 * MOE, moe=2, dense=1, embedding=1, head=0),
          1: dict(forward=3 * MOE + "g(?!r)", moe=3, dense=0, embedding=0, head=1)}
LETTERS = {"all_gather": "g", "reduce_scatter": "r", "all_to_all": "a"}


def load(folder):
    folder = Path(folder)
    run = json.loads((folder / "run-node0.json").read_text(encoding="utf8"))
    require(run["pe"] == "PE_moe" and run["status"] == "TRAINER_COMPLETED", "Run report")
    require(run["reference_sha"] == REFERENCE_SHA, "Reference revision")
    require(run["manifest_sha256"] == digest(read(MANIFEST)), "Manifest")
    require(not run["cpu_smoke_test"], "A smoke test is not evidence")
    ranks = {}
    for i in range(8):
        raw = (folder / f"rank{i}.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == run["rank_files_sha256"][f"rank{i}.json"], "Rank hash")
        data = json.loads(raw)
        require(data["rank"] == i and data["backend"] == "nccl" and data["unresolved"] == 0, "Rank header")
        for event in data["events"]:
            group = data["groups"].get(event["group_name"])
            require(group and event["members"] == group["members"] and i in group["members"], "Group")
        ranks[i] = data
    return run, ranks


def family(event):
    """Name the logical family of one call inside the training step."""
    sites, op, group = " ".join(event["sites"]), event["op"], event["group"]
    shape = event["shapes"][0] if event["shapes"] else None
    if group == "world":
        return "aux:barrier"
    if group == "pp":
        if op in ("send", "recv"):
            return "pp:tensor" if "_batch_p2p" in sites else "aux:pipeline handshake"
        return "aux:gradient norm" if "clip_grad_norm" in sites else "aux:pipeline handshake"
    if group in ("batch", "loss"):
        return "aux:expert bias" if "_update_expert_bias" in sites else "aux:token count and logging"
    if group in ("fsdp", "efsdp") and op in ("all_gather", "reduce_scatter"):
        return f"{group}:{op}"
    if "_math_ops.py" in sites:
        return "aux:gradient norm"
    backward = "_redistribute_backward" in sites or "/_backward.py" in sites
    if op in LETTERS:
        return "cotangent:" + op if backward else "forward"
    if "torchtitan/components/loss.py" in sites:
        return "loss"
    if group == "tp" and op == "all_reduce":
        if event["phase"] != "forward_backward":
            return "aux:expert bias"
        return "cotangent:all_reduce" if len(shape) == 3 else "tp gradient:" + "x".join(map(str, shape))
    return "UNKNOWN"


def value(expression, symbols):
    require(re.fullmatch(r"[A-Za-z0-9_+*() ]+", expression), "Expression")
    return eval(expression, {"__builtins__": {}}, symbols)  # noqa: S307  checked above


def buffers(templates, symbols):
    """Buffer size of each FSDP unit predicted by the map's parameter templates."""
    units = Counter()
    for row in templates:
        t = row["template"]
        if t["transition"] != "AllGather" or t["tensor_signature"][2] != "param":
            continue
        size = 1
        for _, expression in t["tensor_signature"][0]:
            size *= value(expression, symbols)
        placement = dict(t["producer_placement"])
        if placement.get("tp", "").startswith("Shard") or placement.get("ep", "").startswith("Shard"):
            size //= 2
        if t["communication_group"] == "efsdp":
            units["experts"] += size * {"L_moe": 1, "2*L_moe": 2}[row["proposed"]]
            continue
        dense, moe, single = {"L": (1, 1, 0), "2*L+1": (2, 2, 1), "L_moe": (0, 1, 0), "2*L_moe": (0, 2, 0),
                              "L-L_moe": (1, 0, 0), "2*(L-L_moe)": (2, 0, 0), "1": (0, 0, 1)}[row["proposed"]]
        units["dense layer"] += dense * size
        units["moe layer"] += moe * size
        units["embedding" if t["consumer_role"] == "Embedding" else "head and final norm"] += single * size
    return dict(units)


def reconcile(folder, candidate):
    run, ranks = load(folder)
    # Same role correction as docs/E010/INICIO-03.md: MoE and SharedExperts are not §1.3 roles.
    templates = corrected(candidate["pes"]["PE_moe"])
    terms = Counter()
    for row in templates:
        t = row["template"]
        if t["communication_group"] == "tp":
            terms[t["transition"], t["producer_role"], t["consumer_role"]] = row["proposed"]
    # What the ordered native forward shows for L = 6 layers, one of them dense.
    require(terms == {("AllGather", "Norm", "Attention"): "L", ("AllGather", "Norm", "ColLinear"): "L",
                      ("AllGather", "Norm", "LMHead"): "1", ("ReduceScatter", "Embedding", "Norm"): "1",
                      ("ReduceScatter", "RowLinear", "Opaque"): "2*L"}, "TP templates")
    symbols = read(MANIFEST)["pes"]["PE_moe"]["simbolos"]
    predicted = buffers(templates, symbols)
    families, checks = Counter(), {}
    for rank, data in ranks.items():
        stage = STAGES[rank // 4]
        named = [(family(e), e) for e in data["events"] if e["step"] is not None]
        count = Counter(name for name, _ in named)
        require(not count["UNKNOWN"], "Unclassified call")
        families.update(count)
        stream = "".join(LETTERS[e["op"]] for name, e in named if name == "forward")
        # Full forwards, then single layers recomputed for the backward.
        pattern = f"(?:{stage['forward']}|{MOE}" + (f"|{DENSE}" if stage["dense"] else "") + ")+"
        require(re.fullmatch(pattern, stream), f"Rank {rank} forward order")
        # The embedding's reduce-scatter opens the stream or follows another one.
        rest, forwards = re.subn(("(?:^|(?<=r))" if stage["embedding"] else "") + stage["forward"], "|", stream)
        backwards = rest.count(MOE) / stage["moe"]
        require(forwards == 9 and backwards in (8, 9), "Pass count")
        require(rest.replace(MOE, "").replace("|", "") == DENSE * int(backwards) * stage["dense"], "Recompute")
        layers = stage["moe"] + stage["dense"]
        require(count["cotangent:reduce_scatter"] == backwards * (2 * layers + stage["head"]), "Cotangent RS")
        require(count["cotangent:all_gather"] == backwards * (2 * layers + stage["embedding"]), "Cotangent AG")
        require(count["cotangent:all_to_all"] == backwards * 2 * stage["moe"], "Cotangent A2A")
        require(count["cotangent:all_reduce"] == backwards * layers, "Cotangent AR")
        require(count["tp gradient:576x256"] == layers and count["tp gradient:8x256"] == stage["moe"], "TP gradients")
        # The final norm sits in the root unit, which reduces after each of the 8 microbatches.
        require(count["tp gradient:256"] == 2 * layers + 8 * stage["head"], "TP norm gradients")
        require(count["loss"] == 3 * 8 * 9 * stage["head"], "Loss reductions")
        require(count["pp:tensor"] == 16, "One activation and one cotangent per microbatch")
        sizes = {"fsdp": {predicted["moe layer"]}, "efsdp": {predicted["experts"]}}
        if stage["embedding"]:
            sizes["fsdp"] |= {predicted["embedding"], predicted["dense layer"]}
        reduced = set(sizes["fsdp"])
        if stage["head"]:
            final = predicted["head and final norm"]
            sizes["fsdp"].add(final)
            # The root unit also reduces the head and the final norm separately.
            reduced |= {final, final - symbols["D"], symbols["D"]}
        for group in ("fsdp", "efsdp"):
            got = {e["shapes"][0][0] * 2 for name, e in named if name == f"{group}:all_gather"}
            require(got == sizes[group], f"Rank {rank} {group} parameter buffers {got}")
            got = {e["shapes"][0][0] for name, e in named if name == f"{group}:reduce_scatter"}
            require(got == (reduced if group == "fsdp" else sizes[group]), f"Rank {rank} {group} gradient buffers {got}")
        # Each unit gathers twice (metadata inference, then the step) and reduces once.
        # The root unit repeats per microbatch, so only its total is fixed here.
        gathers = 2 * (layers + stage["embedding"]) + 19 * stage["head"]
        reduces = layers + stage["embedding"] + 10 * stage["head"]
        require(count["fsdp:all_gather"] == gathers and count["fsdp:reduce_scatter"] == reduces, "FSDP call count")
        require(count["efsdp:all_gather"] == 2 * stage["moe"] and
                count["efsdp:reduce_scatter"] == stage["moe"], "Expert FSDP call count")
        checks[str(rank)] = dict(forward_passes=forwards, backward_passes=int(backwards), calls=len(named))
    foreign = sorted({t["template"][side] for t in templates for side in ("producer_role", "consumer_role")} - ROLES)
    covered = ("forward", "fsdp:", "efsdp:", "pp:tensor")
    uncovered = [
        ("tp", "ReduceScatter", "activation cotangents of the forward all-gathers", "13 sites: L+L+1", "cotangent:reduce_scatter"),
        ("tp", "AllGather", "activation cotangents of the forward reduce-scatters", "13 sites: 2*L+1", "cotangent:all_gather"),
        ("tp", "AllReduce", "activation cotangent [B,S,Rkv] entering wkv_b", "L", "cotangent:all_reduce"),
        ("ep", "Dispatch/Combine", "activation cotangents of combine and dispatch", "L_moe each", "cotangent:all_to_all"),
        ("tp", "AllReduce", "gradient of the D-wide norms", "2*L+1", "tp gradient:256"),
        ("tp", "AllReduce", "gradient of wkv_a", "L", "tp gradient:576x256"),
        ("tp", "AllReduce", "gradient of the router", "L_moe", "tp gradient:8x256"),
        ("tp", "AllReduce", "vocabulary-parallel cross entropy: max, sum, sum", "3 sites", "loss"),
        ("pp", "SendRecv", "activation cotangent, opposite direction", "P-1", "pp:tensor (half)")]
    return dict(
        status="NATIVE_TRACE_RECONCILED_WITH_GAPS", pe="PE_moe", e0_closed=False, e6_computed=False,
        reference_sha=run["reference_sha"], manifest_sha256=run["manifest_sha256"],
        trace_tool_sha=run["planlock_sha"], run_id=run["run_id"], rank_files_sha256=run["rank_files_sha256"],
        torch=run["probe"]["torch"], nccl=run["probe"]["nccl"],
        gpus=dict(Counter(d["name"] for d in run["probe"]["devices"])),
        templates=len(templates),
        map_fingerprint=digest([[r["template"], r["proposed"]] for r in templates]), predicted_buffers=predicted, ranks=checks,
        calls_in_step=sum(families.values()), families=dict(sorted(families.items())),
        calls_assigned_to_map=sum(n for k, n in families.items() if k.startswith(covered)) - families["pp:tensor"] // 2,
        uncovered=[dict(zip(("group", "transition", "what", "multiplicity", "family"), row)) for row in uncovered],
        auxiliary=sorted(k[4:] for k in families if k.startswith("aux:")),
        roles_outside_vocabulary=foreign,
        limits=["FSDP templates are confirmed jointly by buffer size, not one by one",
                "module names and placements are not recorded in the trace",
                "shared experts and routed experts are told apart by call order"])


if __name__ == "__main__":
    report = reconcile(sys.argv[1], read(Path(sys.argv[2])))
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text, encoding="utf8")
    print(text)

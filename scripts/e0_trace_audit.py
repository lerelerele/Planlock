"""Audit one native trace directory without importing PyTorch."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from e0_nccl_validation import REFERENCE_SHA
from e0_trace_format import (COMPLETE, MANIFEST_DIGEST, SMOKE, SUPPORTED_SCHEMAS, WORLD_SIZES,
                             kind_of, sha256, write_json)


WIDTH = {name: n for n, names in (
    (1, "bool uint8 int8 float8_e4m3fn float8_e5m2"),
    (2, "int16 uint16 float16 bfloat16"),
    (4, "int32 uint32 float32 complex32"),
    (8, "int64 uint64 float64 complex64"),
    (16, "complex128"),
) for name in names.split()}
OPS = {"all_reduce", "all_gather", "reduce_scatter", "all_to_all", "barrier", "send",
       "recv", "broadcast", "gather", "scatter", "reduce"}
INCOMPLETE = "INCOMPLETE"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse(raw):
    def unique(items):
        obj = dict(items)
        require(len(items) == len(obj), "duplicate JSON key")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def claims(status):
    return dict(native_nccl_trace=status == COMPLETE, seven_fields_reconciled=False,
                e6_computed=False, e0_closed=False)


def nodes(folder, problems):
    reports = {}
    for path in sorted(folder.glob("run-node*.json")):
        report = parse(path.read_bytes())
        node = report["node_rank"]
        require(type(node) is int and path.name == f"run-node{node}.json" and node not in reports,
                f"invalid node file {path.name}")
        reports[node] = report
    require(0 in reports, "missing coordinator report")
    first = reports[0]
    pe = first["pe"]
    size = WORLD_SIZES[pe]
    fields = ("schema", "pe", "planlock_sha", "reference_sha", "manifest_sha256",
              "nnodes", "nproc_per_node", "steps", "cpu_smoke_test", "dispatch_check", "run_id")
    require(type(first["schema"]) is int and first["schema"] in SUPPORTED_SCHEMAS,
            "unsupported trace schema, repeat the run")
    require(first["reference_sha"] == REFERENCE_SHA and first["manifest_sha256"] == MANIFEST_DIGEST,
            "unexpected reference or manifest")
    require(re.fullmatch(r"[a-f0-9]{40}", first["planlock_sha"]) and
            re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", first["run_id"]), "invalid source or job ID")
    require(all(type(first[k]) is int and first[k] > 0 for k in ("steps", "nproc_per_node", "nnodes")), "invalid dimensions")
    local = first["nproc_per_node"]
    require(first["nnodes"] * local == size and (pe != "PE_moe" or local == 8),
            "incorrect topology")
    require(sorted(reports) == list(range(first["nnodes"])), "missing or extra nodes")
    smoke = first["cpu_smoke_test"]
    require(type(smoke) is bool and type(first["dispatch_check"]) is bool and
            (not first["dispatch_check"] or (smoke and pe == "PE_moe")), "invalid smoke flags")
    hashes = {}
    device_ids = set()
    for node, report in reports.items():
        require(all(type(report[k]) is type(first[k]) and report[k] == first[k] for k in fields),
                "node reports disagree")
        if (report["status"] != "TRAINER_COMPLETED" or type(report["returncode"]) is not int
                or report["returncode"] != 0 or report["e0_closed"] is not False):
            problems.add("a node did not complete the trainer")
        if node == 0 and report.get("completion_marker") is not True:
            problems.add("coordinator log lacks completion marker")
        files = report["rank_files_sha256"]
        if set(files) != {f"rank{node*local+i}.json" for i in range(local)}:
            problems.add(f"node {node} inventory mismatch")
        hashes.update(files)
        if smoke:
            require(report["probe"] is None, "GPU metadata in CPU trace")
        elif report["status"] == "TRAINER_COMPLETED":
            probe = report["probe"]
            require(probe["cuda"] and probe["nccl"] and len(probe["devices"]) == local,
                    "incomplete CUDA/NCCL probe")
            require(probe["local_collective"] == dict(backend="nccl", ranks=local,
                                                      total=local*(local+1)//2),
                    "local NCCL all_reduce not verified")
            for key in ("torch", "cuda", "nccl"):
                require(probe[key] == first["probe"][key], "inconsistent GPU runtimes")
            for device in probe["devices"]:
                require(device["name"] and device["memory_bytes"] > 0, "invalid CUDA device")
                uid = device["id"]
                if uid is not None:
                    require(re.fullmatch("[a-f0-9]{64}", uid) and uid not in device_ids,
                            "duplicate or invalid GPU identity")
                    device_ids.add(uid)
    return first, hashes


def validate_payload(event):
    op, shapes, types = event["op"], event["shapes"], event["dtypes"]
    require(event["api"] in ("c10d", "functional") and op in OPS and kind_of(event["call"]) == op,
            "invalid operation")
    require(isinstance(shapes, list) and isinstance(types, list) and len(shapes) == len(types)
            and (shapes or op == "barrier"), "missing tensor metadata")
    size = 0
    for shape, dtype in zip(shapes, types):
        require(isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape)
                and dtype in WIDTH, "invalid tensor shape or dtype")
        size += math.prod(shape) * WIDTH[dtype]
    # Some expert exchanges have zero rows.
    require(type(event["tensor_bytes"]) is int and event["tensor_bytes"] == size,
            "invalid tensor byte count")
    require(isinstance(event["sites"], list) and all(isinstance(s, str) and s for s in event["sites"]),
            "invalid call sites")


def validate_context(event, axes):
    """Schema 3 context. Reconciliation needs it, so its absence is an error."""
    require(all(v is None or isinstance(v, str) for v in (event["module"], event["backward"])),
            "invalid module context")
    move, packed, edge = (event.get(k) for k in ("redistribution", "parameters", "edge"))
    if move is not None:
        require(move["mesh"] and len(move["mesh"]) == len(move["source"]) == len(move["target"])
                and all(isinstance(p, str) and p for p in move["source"] + move["target"])
                and all(type(n) is int and n >= 0 for n in move["shape"]), "invalid placements")
    if packed is not None:
        require(packed and all(isinstance(p["name"], str) and p["name"]
                               and all(type(n) is int and n > 0 for n in p["shape"]) for p in packed),
                "invalid parameter list")
    if edge is not None:
        require(edge["direction"] in ("activation", "cotangent") and edge["end"] == event["op"]
                and type(edge["stage"]) is int and edge["stage"] >= 0, "invalid pipeline edge")
    if event["phase"] != "forward_backward":
        return
    if event["op"] in ("all_gather", "reduce_scatter"):
        if {"fsdp", "efsdp"} & set(axes):
            require(packed, "FSDP buffer without its parameters")
        elif "tp" in axes:
            require(move, "TP redistribution without placements")
    if ("pp" in axes and event["op"] in ("send", "recv")
            and any("float" in dtype for dtype in event["dtypes"])):
        require(edge, "pipeline tensor without its edge")


def validate_groups(rank, groups, world_size, registry, owners, labels):
    require(isinstance(groups, dict) and groups, "missing registry")
    world = False
    for name, info in groups.items():
        axes, members = info["labels"], info["members"]
        require(name and isinstance(axes, list) and all(isinstance(a, str) and a for a in axes)
                and len(set(axes)) == len(axes), "invalid mesh labels")
        require(isinstance(members, list) and all(type(i) is int and 0 <= i < world_size for i in members)
                and members == sorted(set(members)) and rank in members, "invalid group membership")
        require(registry.setdefault(name, info) == info, "inconsistent group registry")
        owners[name].add(rank)
        for label in axes:
            labels[label].add(tuple(members))
            if label == "world":
                require(members == list(range(world_size)), "invalid world group")
                world = True
    require(world, "missing world group")


def verify_participants(registry, owners, calls, problems):
    for name, info in registry.items():
        members = info["members"]
        if set(members) != owners[name]:
            problems.add(f"missing membership for group {name}")
        # Blocking and asynchronous pipeline sends may interleave differently.
        # Compare sends and receives independently of local ordering.
        sent, received, collectives = Counter(), Counter(), []
        for rank in members:
            sequence = []
            for e in calls.get((name, rank), ()):
                op = e["op"]
                key = (e["step"], tuple(e["dtypes"]), tuple(map(tuple, e["shapes"])))
                if op in ("send", "recv"):
                    (sent if op == "send" else received)[key] += 1
                else:
                    # All-to-all permits uneven splits, including empty inputs.
                    sequence.append((op, key[:2] if op == "all_to_all" else key))
            collectives.append(sequence)
        if sent != received or any(s != collectives[0] for s in collectives[1:]):
            problems.add(f"peer calls disagree in group {name}")


def inspect_trace(folder):
    problems = set()
    first, hashes = nodes(folder, problems)
    size, local = WORLD_SIZES[first["pe"]], first["nproc_per_node"]
    smoke = first["cpu_smoke_test"]
    ranks, digests = {}, {}
    for path in sorted(folder.glob("rank*.json")):
        raw = path.read_bytes()
        data = parse(raw)
        rank = data["rank"]
        require(type(rank) is int and rank not in ranks and 0 <= rank < size
                and path.name == f"rank{rank}.json", f"unexpected rank file {path.name}")
        ranks[rank] = data
        digests[path.name] = sha256(raw)
    if sorted(ranks) != list(range(size)):
        problems.add("missing ranks")
    if digests != hashes:
        problems.add("rank files do not match the launch inventory")
    registry, owners, labels = {}, defaultdict(set), defaultdict(set)
    counts, calls, unresolved, unlabeled = Counter(), defaultdict(list), 0, 0
    for rank, data in sorted(ranks.items()):
        context = f"rank {rank}"
        expected = dict(schema=first["schema"], world_size=size, steps=first["steps"],
                        completed_steps=first["steps"], trainer_completed=True,
                        cpu_smoke_test=smoke, node_rank=rank // local, local_rank=rank % local,
                        run_id=first["run_id"], device=None if smoke else rank % local)
        if any(k not in data or type(data[k]) is not type(v) or data[k] != v for k, v in expected.items()):
            problems.add(f"{context} ran another configuration or did not finish")
        check = data.get("dispatch_check")
        events = data["events"]
        require(isinstance(events, list) and events, f"{context} empty trace")
        if first["dispatch_check"] or check is not None:
            if not (first["dispatch_check"] and check and check["ordered_subset"] is True
                    and check["recorded_events"] == len(events)
                    and 0 < check["dispatch_events"] <= len(events)):
                problems.add(f"{context} failed the dispatch cross-check")
        groups = data["groups"]
        validate_groups(rank, groups, size, registry, owners, labels)
        progress = defaultdict(set)
        rank_unknown = last = 0
        for index, event in enumerate(events):
            require(type(event["index"]) is int and event["index"] == index,
                    f"{context} event index mismatch")
            validate_payload(event)
            step, phase = event["step"], event["phase"]
            if step is None:
                require(last == 0 and phase is None, f"{context} misplaced setup event")
            else:
                require(type(step) is int and 1 <= step <= first["steps"] and step >= last
                        and phase in ("step_other", "forward_backward", "after_step"),
                        f"{context} invalid step or phase")
                last = step
            name = event["group_name"]
            known = groups.get(name)
            if known is None:
                rank_unknown += 1
                problems.add("calls without a registered group")
                continue
            axes, members = known["labels"], known["members"]
            if not axes:
                unlabeled += 1
                problems.add("calls without a mesh label")
            if event["members"] != members or not all(type(i) is int for i in event["members"]):
                problems.add(f"{context} event {index} has foreign members")
            if event["group"] != ("+".join(axes) or "unlabeled"):
                problems.add(f"{context} event {index} has incorrect labels")
            if first["schema"] >= 3:
                validate_context(event, axes)
            calls[name, rank].append(event)
            if phase == "forward_backward" and event["op"] != "barrier" and event["sites"]:
                for axis in axes:
                    if ((axis == "ep" and event["op"] == "all_to_all") or
                            (axis == "pp" and event["op"] in ("send", "recv")) or
                            (axis in ("tp", "fsdp") and event["op"] in
                             ("all_reduce", "all_gather", "reduce_scatter"))):
                        progress[step].add(axis)
            scope = "setup" if step is None else f"step{step}"
            counts[(scope, phase or "", event["group"], event["op"], event["api"])] += 1
        axes = {"tp", "fsdp", "pp"}
        if first["pe"] == "PE_moe":
            axes.add("ep")
            for label, mask in (("tp", 1), ("ep", 1), ("pp", 4), ("fsdp", 2)):
                matches = [v["members"] for v in groups.values() if label in v["labels"]]
                if matches != [sorted([rank, rank ^ mask])]:
                    problems.add(f"{context} unexpected {label} mesh")
        if len(progress) != first["steps"] or any(not axes <= v for v in progress.values()):
            problems.add(f"{context} missing training-step collectives")
        if type(data["unresolved"]) is not int or data["unresolved"] != rank_unknown:
            problems.add(f"{context} miscounts unresolved calls")
        unresolved += rank_unknown
    verify_participants(registry, owners, calls, problems)
    backends = sorted({data["backend"] for data in ranks.values()})
    versions = sorted({data["torch"] for data in ranks.values()})
    if len(versions) != 1 or not versions[0] or (not smoke and versions[0] != first["probe"]["torch"]):
        problems.add("inconsistent PyTorch versions")
    if not smoke and backends != ["nccl"]:
        problems.add("backend is not NCCL")
    if smoke and backends != ["gloo"]:
        problems.add("CPU smoke test requires Gloo")
    status = INCOMPLETE if problems else SMOKE if smoke else COMPLETE
    return dict(
        status=status, problems=sorted(problems), pe=first["pe"], run_id=first["run_id"],
        planlock_sha=first["planlock_sha"], reference_sha=first["reference_sha"],
        manifest_sha256=first["manifest_sha256"], world_size=size, steps=first["steps"],
        backends=backends, torch=versions, events=sum(len(r["events"]) for r in ranks.values()),
        unresolved=unresolved, unlabeled=unlabeled,
        groups={label: sorted(map(list, members)) for label, members in sorted(labels.items())},
        calls=[dict(scope=k[0], phase=k[1], group=k[2], op=k[3], api=k[4], count=count)
               for k, count in sorted(counts.items())],
        rank_files_sha256=digests, claims=claims(status))


def audit(folder):
    try:
        return inspect_trace(Path(folder))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, RecursionError) as exc:
        return dict(status=INCOMPLETE, problems=[f"invalid trace: {exc}"], claims=claims(INCOMPLETE))


def write_summary(folder):
    summary = audit(folder)
    write_json(Path(folder) / "trace-summary.json", summary)
    return summary

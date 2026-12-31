"""Process-group checks for the eight-rank synthetic E0.10 fixture only."""
from collections import Counter, defaultdict
from math import prod

from planlock_v5 import require


# TP and EP share ranks, but use distinct process groups.
PARTNER = {"tp": 1, "ep": 1, "fsdp": 2, "pp": 4}
OPS = {
    "_c10d_functional.all_gather_into_tensor.default": "tp",
    "_c10d_functional.reduce_scatter_tensor.default": "tp",
    "_c10d_functional.all_reduce.default": "tp",
    "_c10d_functional.all_to_all_single.default": "ep",
    "c10d._allgather_base_.default": "fsdp",
    "c10d._reduce_scatter_base_.default": "fsdp",
    "c10d.send.default": "pp",
    "c10d.recv_.default": "pp",
}
ALLREDUCE = "c10d.allreduce_.default"
FIELDS = {"op", "site", "group", "shape", "tensor_bytes"}


def validate_registry(rows):
    """Check each job independently. Process group names are local to the job."""
    require(len(rows) == 8 and all(isinstance(row.get("groups"), dict) for row in rows),
            "eight group registries required")
    for rank, row in enumerate(rows):
        groups = row["groups"]
        seen = Counter()
        for name, group in groups.items():
            require(isinstance(name, str) and name and isinstance(group, dict)
                    and set(group) == {"label", "members"}, "invalid process group")
            label, members = group["label"], group["members"]
            require(isinstance(label, str) and label and isinstance(members, list)
                    and all(type(i) is int and 0 <= i < 8 for i in members)
                    and members == sorted(set(members)) and rank in members, "invalid group members")
            for i in members:
                require(rows[i]["groups"].get(name) == group, "peer registry mismatch")
            if label in PARTNER:
                require(members == sorted((rank, rank ^ PARTNER[label])), "wrong mesh members")
                seen[label] += 1
        require(seen == {key: 1 for key in PARTNER}, "missing or ambiguous mesh group")


def verify_event(event, registry, step, index):
    require(set(event) == FIELDS | {"group_name", "members"}, "incomplete group evidence")
    name = event["group_name"]
    require(isinstance(name, str) and name in registry, "unknown group name")
    group = registry[name]
    label = event["group"]
    require(label in PARTNER and label == group["label"]
            and event["members"] == group["members"]
            and all(type(m) is int for m in event["members"]), "event group mismatch")
    op, shape, size = event["op"], event["shape"], event["tensor_bytes"]
    require(isinstance(shape, list) and shape and all(type(n) is int and n >= 0 for n in shape)
            and type(size) is int and size >= 0, "invalid payload")
    # The first four calls establish the pipeline, including two scalar
    # AllReduces. The other c10d AllReduces belong to TP, even in step 1.
    startup = step == "1" and index < 4
    if op == ALLREDUCE:
        expected = "pp" if startup else "tp"
        require(shape == ([1] if startup else [4, 16, 64]), "AllReduce payload")
    else:
        expected = OPS.get(op)
    require(label == expected and (not startup or label == "pp"), "wrong collective group")
    if label == "pp":
        require(shape == ([1] if startup else [2, 16, 256]), "pipeline payload")
    width = 8 if (label == "ep" and shape == [2, 4]) or (
        op == "_c10d_functional.all_gather_into_tensor.default" and event["site"] == "tok_embeddings"
    ) else 4
    require(size == prod(shape) * width, "payload byte count")


def verify_pair(label, left, right):
    """Compare participants in group order, separating the two pipeline directions."""
    require(len(left) == len(right) > 0, "missing participant")
    if label == "pp":
        def payloads(events, op):
            return [(e["shape"], e["tensor_bytes"]) for e in events if e["op"] == op]

        for a, b in ((left, right), (right, left)):
            require(payloads(a, "c10d.send.default") == payloads(b, "c10d.recv_.default"),
                    "pipeline direction mismatch")
        require(payloads(left, ALLREDUCE) == payloads(right, ALLREDUCE), "pipeline initialization")
        return
    for a, b in zip(left, right, strict=True):
        require(a["op"] == b["op"], "participant order mismatch")
        x, y = a["shape"], b["shape"]
        if label == "ep":
            # Routed tokens need not split evenly. Two owners, 32 tokens
            # each, top-3 routing. Count exchanges carry a 2 x 4 table.
            require(x == y == [2, 4] or
                    (x[1:] == y[1:] == [256] and x[0] + y[0] == 2 * 32 * 3),
                    "EP token conservation")
        else:
            require(x == y and a["tensor_bytes"] == b["tensor_bytes"], "peer payload mismatch")


def audit_groups(rows, base):
    validate_registry(rows)
    validate_registry(base)
    steps = {}
    operators = defaultdict(Counter)
    used = set()
    pairs = 0
    for step in ("1", "2", "3"):
        calls = defaultdict(list)
        counts = Counter()
        for rank, row in enumerate(rows):
            for index, event in enumerate(row["runs"][step]["events"]):
                verify_event(event, row["groups"], step, index)
                label = event["group"]
                used.add(event["group_name"])
                calls[rank, label].append(event)
                counts[label] += 1
                operators[event["op"]][label] += 1
        for label, mask in PARTNER.items():
            for i in range(8):
                if i < (i ^ mask):
                    verify_pair(label, calls[i, label], calls[i ^ mask, label])
                    pairs += len(calls[i, label])
        steps[step] = dict(counts)
    return dict(by_step=steps, by_operator={op: dict(c) for op, c in operators.items()},
                process_groups_used=len(used), participant_pairs=pairs, unresolved=0)

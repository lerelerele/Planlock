"""Small independent checks. No external files or PyTorch required."""
from collections import Counter
from copy import deepcopy
from math import prod
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e0_vocab_groups import ALLREDUCE, audit_groups, validate_registry, verify_event, verify_pair
from e0_vocab_replay import match_rank


def fixture():
    rows = []
    for rank in range(8):
        groups = {}
        for label, partner in [("tp", rank ^ 1), ("ep", rank ^ 1), ("fsdp", rank ^ 2), ("pp", rank ^ 4)]:
            key = f"{label}_{min(rank, partner)}"
            groups[key] = dict(label=label, members=sorted((rank, partner)))
        rows.append(dict(groups=groups, runs={}))
    return rows


def event(row, label, op, shape, width=4):
    name, = (key for key, g in row["groups"].items() if g["label"] == label)
    return dict(group=label, group_name=name, members=row["groups"][name]["members"].copy(),
                op=op, tensor_bytes=width*prod(shape), site="other", shape=shape)


class RegisteredGroups(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.rank = self.rows[0]
        self.group = self.rank["groups"]

    def test_equal_members_do_not_identify_a_mesh(self):
        validate_registry(self.rows)
        self.assertEqual(self.group["tp_0"]["members"], self.group["ep_0"]["members"])
        tp = event(self.rank, "tp", ALLREDUCE, [4, 16, 64])
        verify_event(tp, self.group, "2", 7)
        for changes in (dict(group_name="ep_0"), dict(group_name="ep_0", group="ep"),
                        dict(group_name="missing"), dict(members=[0, 2]), dict(group="unresolved"),
                        dict(group_name=None), dict(tensor_bytes=42)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_event({**tp, **changes}, self.group, "2", 7)

    def test_member_disagreement(self):
        self.rows[1]["groups"]["ep_0"]["members"] = [1, 0]
        self.assertRaises(ValueError, validate_registry, self.rows)

    def test_duplicate_group(self):
        for row in self.rows[:2]:
            row["groups"]["alias"] = row["groups"]["tp_0"].copy()
        self.assertRaises(ValueError, validate_registry, self.rows)

    def test_wrong_mesh_even_if_peers_agree(self):
        for i in (0, 2):
            self.rows[i]["groups"]["fake"] = dict(label="ep", members=[0, 2])
        self.assertRaises(ValueError, validate_registry, self.rows)

    def test_startup_allreduce(self):
        pp = event(self.rank, "pp", ALLREDUCE, [1])
        verify_event(pp, self.group, "1", 0)
        self.assertRaises(ValueError, verify_event, pp, self.group, "2", 0)
        self.assertRaises(ValueError, verify_event, pp, self.group, "1", 5)

    def test_uneven_expert_splits(self):
        def ep(size):
            return event(self.rank, "ep", "_c10d_functional.all_to_all_single.default", [size, 256])
        verify_pair("ep", [ep(91)], [ep(101)])
        self.assertRaises(ValueError, verify_pair, "ep", [ep(91)], [ep(102)])
        self.assertRaises(ValueError, verify_pair, "ep", [ep(91)], [])

    def test_pipeline_direction(self):
        send = event(self.rank, "pp", "c10d.send.default", [2, 16, 256])
        recv = event(self.rank, "pp", "c10d.recv_.default", [2, 16, 256])
        verify_pair("pp", [send], [recv])
        self.assertRaises(ValueError, verify_pair, "pp", [recv], [recv])

    def test_peer_order(self):
        a = event(self.rank, "fsdp", "c10d._allgather_base_.default", [128])
        b = event(self.rank, "fsdp", "c10d._reduce_scatter_base_.default", [128])
        verify_pair("fsdp", [a, b], [a, b])
        self.assertRaises(ValueError, verify_pair, "fsdp", [a, b], [b, a])

    def test_missing_registry_on_control(self):
        controls = deepcopy(self.rows)
        controls[1].pop("groups")
        self.assertRaises(ValueError, audit_groups, self.rows, controls)

    def test_registered_counts(self):
        base = deepcopy(self.rows)
        for i, row in enumerate(self.rows):
            for step in ("1", "2", "3"):
                events = []
                if step == "1":
                    for op in (ALLREDUCE, "c10d.send.default", "c10d.recv_.default", ALLREDUCE):
                        events.append(event(row, "pp", op, [1]))
                events.extend([
                    event(row, "tp", ALLREDUCE, [4, 16, 64]),
                    event(row, "ep", "_c10d_functional.all_to_all_single.default", [2, 4], 8),
                    event(row, "fsdp", "c10d._allgather_base_.default", [256]),
                    event(row, "pp", "c10d.send.default" if i < 4 else "c10d.recv_.default", [2, 16, 256]),
                ])
                row["runs"][step] = dict(events=events)
        info = audit_groups(self.rows, base)
        self.assertEqual(info["process_groups_used"], 16)
        self.assertEqual(info["participant_pairs"], 64)
        self.assertEqual(info["by_step"]["1"]["pp"], 40)
        self.assertEqual(info["by_operator"][ALLREDUCE], dict(tp=24, pp=16))


class HistoricalMatch(unittest.TestCase):
    def setUp(self):
        old = dict(group="unresolved", op=ALLREDUCE, site="other", shape=[1], tensor_bytes=4)
        self.before = dict(rank=0, runs={"1": dict(events=[old], params={"x": {"weight": "a"}})})
        self.after = deepcopy(self.before)
        self.after["groups"] = {"x": dict(label="pp", members=[0, 4])}
        self.after["runs"]["1"]["events"][0].update(group="pp", group_name="x", members=[0, 4])

    def test_only_resolve_missing_labels(self):
        changes = Counter()
        self.assertEqual(match_rank(self.before, self.after, changes), 1)
        self.assertEqual(changes, {"pp": 1})
        self.before["runs"]["1"]["events"][0]["group"] = "tp"
        self.assertRaises(ValueError, match_rank, self.before, self.after, Counter())

    def test_tensor_drift(self):
        self.after["runs"]["1"]["params"]["x"]["weight"] = "b"
        self.assertRaises(ValueError, match_rank, self.before, self.after, Counter())

    def test_event_drift(self):
        self.after["runs"]["1"]["events"][0]["site"] = "changed"
        self.assertRaises(ValueError, match_rank, self.before, self.after, Counter())


if __name__ == "__main__":
    unittest.main()

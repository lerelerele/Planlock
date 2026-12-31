import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import e0_native_trace as native  # noqa: E402


def event(index, group_name, group, members, op="all_gather", step=1):
    return dict(index=index, op=op, api="c10d", call=op, group_name=group_name, group=group,
                members=members, step=step, phase="forward_backward" if step else None,
                shapes=[[4]], dtypes=["float32"], tensor_bytes=16, sites=[])


def write_trace(folder, *, backend="nccl", smoke=False, world=8, mutate=None):
    run = dict(status="TRAINER_COMPLETED", pe="PE_moe", planlock_sha="a" * 40,
               reference_sha=native.REFERENCE_SHA, manifest_sha256="b" * 64, nnodes=1,
               node_rank=0, nproc_per_node=8, steps=1, cpu_smoke_test=smoke, returncode=0,
               duration_seconds=1.0, log_tail="", e0_closed=False)
    (folder / "run-node0.json").write_text(json.dumps(run))
    for rank in range(world):
        pair = [rank - rank % 2, rank - rank % 2 + 1]
        data = dict(schema=1, rank=rank, world_size=8, backend=backend, torch="2.16.0",
                    cpu_smoke_test=smoke, steps=1, unresolved=0,
                    groups={"0": dict(labels=["world"], members=list(range(8))),
                            "5": dict(labels=["tp"], members=pair)},
                    events=[event(0, "0", "world", list(range(8)), "barrier", None),
                            event(1, "5", "tp", pair)])
        if mutate:
            mutate(rank, data)
        (folder / f"rank{rank}.json").write_text(json.dumps(data))


class AuditTest(unittest.TestCase):
    def audit(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            write_trace(Path(directory), **kwargs)
            return native.audit(directory)

    def test_complete_nccl_trace(self):
        summary = self.audit()
        self.assertEqual(summary["status"], native.COMPLETE)
        self.assertEqual(summary["events"], 16)
        self.assertEqual(summary["groups"]["tp"], [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(len(summary["rank_files_sha256"]), 8)
        self.assertTrue(summary["claims"]["native_nccl_trace"])
        self.assertFalse(summary["claims"]["e0_closed"])
        self.assertFalse(summary["claims"]["e6_computed"])

    def test_smoke_test_is_never_evidence(self):
        summary = self.audit(backend="gloo", smoke=True)
        self.assertEqual(summary["status"], native.SMOKE)
        self.assertFalse(summary["claims"]["native_nccl_trace"])

    def test_gloo_without_smoke_flag_is_incomplete(self):
        self.assertIn("backend is not NCCL", self.audit(backend="gloo")["problems"])

    def test_missing_rank(self):
        summary = self.audit(world=7)
        self.assertEqual(summary["status"], "INCOMPLETE")
        self.assertIn("missing ranks", summary["problems"])

    def test_unresolved_call(self):
        def mutate(rank, data):
            if rank == 3:
                data["events"].append(event(2, "99", "unresolved", None))
                data["unresolved"] = 1
        summary = self.audit(mutate=mutate)
        self.assertEqual(summary["unresolved"], 1)
        self.assertEqual(summary["status"], "INCOMPLETE")

    def test_foreign_group(self):
        def mutate(rank, data):
            if rank == 0:
                data["groups"]["5"]["members"] = [2, 3]
                data["events"][1]["members"] = [2, 3]
        self.assertIn("rank 0 called a group it does not belong to", self.audit(mutate=mutate)["problems"])

    def test_failed_cross_check(self):
        def mutate(rank, data):
            data["dispatch_check"] = dict(dispatch_events=1, recorded_events=2, ordered_subset=rank != 5)
        self.assertIn("rank 5 failed the dispatch cross-check", self.audit(mutate=mutate)["problems"])


class CommandTest(unittest.TestCase):
    def test_single_node_command(self):
        args = native.argparse.Namespace(nproc_per_node=8, nnodes=1, steps=1, cpu_smoke_test=False)
        command = native.command("PE_moe", args, "/tmp/dump")
        self.assertIn("e0_trace_entry", command)
        self.assertNotIn("--training.seq_len", command)
        self.assertEqual(command[command.index("--config") + 1], "PE_moe")

    def test_multinode_command_needs_endpoint(self):
        args = native.argparse.Namespace(nproc_per_node=4, nnodes=8, node_rank=2, steps=1,
                                         cpu_smoke_test=False, rdzv_endpoint="node0",
                                         local_address=None)
        with self.assertRaises(ValueError):
            native.command("PE_dense", args, "/tmp/dump")
        args.rdzv_endpoint = "10.0.0.1:29500"
        command = native.command("PE_dense", args, "/tmp/dump")
        self.assertIn("--node_rank=2", command)
        self.assertIn("--master_addr=10.0.0.1", command)

    def test_environment_never_inherits_smoke_flags(self):
        import os
        os.environ["PLANLOCK_TRACE_CPU"] = "1"
        try:
            env = native.runtime_env(Path("/ref"), "/tmp/x", Path("/tmp/out"), None, False)
        finally:
            del os.environ["PLANLOCK_TRACE_CPU"]
        self.assertNotIn("PLANLOCK_TRACE_CPU", env)
        self.assertNotIn("PLANLOCK_TRACE_CHECK", env)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class EntryTest(unittest.TestCase):
    def test_canonical_names(self):
        import e0_trace_entry as entry
        cases = {"_allgather_base": "all_gather", "all_gather_into_tensor": "all_gather",
                 "_reduce_scatter_base_": "reduce_scatter", "reduce_scatter_tensor": "reduce_scatter",
                 "allreduce_": "all_reduce", "all_reduce": "all_reduce", "alltoall_base_": "all_to_all",
                 "all_to_all_single": "all_to_all", "recv_": "recv", "send": "send",
                 "reduce_scatter_tensor_coalesced": "reduce_scatter", "barrier": "barrier"}
        for name, kind in cases.items():
            self.assertEqual(entry.kind_of(name), kind, name)

    def test_payload_is_the_input_tensor(self):
        import torch
        import e0_trace_entry as entry
        out, inp = torch.empty(8), torch.empty(4)
        self.assertIs(entry.payload_of((out, inp, object()))[0], inp)
        self.assertIs(entry.payload_of(([inp], 3, 0))[0], inp)
        self.assertEqual(entry.payload_of((object(),)), [])


if __name__ == "__main__":
    unittest.main()

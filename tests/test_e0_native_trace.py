import importlib.util
import json
from unittest import mock
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import e0_native_trace as native  # noqa: E402


def event(index, group_name, group, members, op="all_gather", step=1):
    row = dict(index=index, op=op, api="c10d", call=op, group_name=group_name, group=group,
                members=members, step=step, phase="forward_backward" if step else None,
                shapes=[[4]], dtypes=["float32"], tensor_bytes=16, sites=["torchtitan/test.py:1:test"],
                module="layers.0", backward=None)
    if group == "tp":
        row["redistribution"] = dict(mesh=["tp"], source=["S(1)"], target=["R"], shape=[1, 8, 4])
    if group == "fsdp":
        row["parameters"] = [dict(name="layers.0.norm.weight", shape=[4])]
    if group == "pp":
        row["edge"] = dict(direction="activation", end=op, stage=0 if op == "send" else 1)
    return row


def write_trace(folder, *, backend="nccl", smoke=False, world=8, mutate=None,
                mutate_run=None, dispatch=False, dense=False):
    """Synthetic schema 3 example. The seal is computed AFTER any semantic mutation."""
    size = 32 if dense else 8
    nproc = 4 if dense else 8
    for node in range(size // nproc):
        probe = dict(torch="2.16.0", cuda="fixture", nccl=[2, 0],
                     local_collective=dict(backend="nccl", ranks=nproc, total=nproc*(nproc+1)//2),
                     devices=[dict(name="fake", memory_bytes=1024, id=None) for _ in range(nproc)])
        run = dict(schema=native.SCHEMA, status="TRAINER_COMPLETED", pe="PE_dense" if dense else "PE_moe",
                   run_id="fixture", planlock_sha="a" * 40, reference_sha=native.REFERENCE_SHA,
                   manifest_sha256=native.MANIFEST_DIGEST, nnodes=size // nproc, node_rank=node,
                   nproc_per_node=nproc, steps=1, cpu_smoke_test=smoke, returncode=0,
                   duration_seconds=1.0, log_tail="Training completed", completion_marker=True, e0_closed=False,
                   dispatch_check=dispatch, rank_files_sha256={}, probe=None if smoke else probe)
        for rank in range(node * nproc, min(world, (node+1) * nproc)):
            groups = {"0": dict(labels=["world"], members=list(range(size)))}
            events = [event(0, "0", "world", list(range(size)), "barrier", None)]
            for label, mask, op in (("tp", 1, "all_gather"), ("pp", size // 2, "send"),
                                    ("fsdp", 2, "reduce_scatter"), ("ep", 1, "all_to_all")):
                if label == "ep" and dense:
                    continue
                pair = sorted([rank, rank ^ mask])
                name = f"{label}_{pair[0]}"
                groups[name] = dict(labels=[label], members=pair)
                if op == "send" and rank == pair[1]:
                    op = "recv"
                events.append(event(len(events), name, label, pair.copy(), op))
            data = dict(schema=native.SCHEMA, rank=rank, world_size=size, backend=backend, torch="2.16.0",
                        cpu_smoke_test=smoke, steps=1, unresolved=0, groups=groups,
                        events=events, trainer_completed=True, completed_steps=1, run_id=run["run_id"],
                        local_rank=rank % nproc, node_rank=node, device=None if smoke else rank % nproc)
            if dispatch:
                data["dispatch_check"] = dict(dispatch_events=2, recorded_events=len(events), ordered_subset=True)
            if mutate:
                mutate(rank, data)
            path = folder / f"rank{rank}.json"
            path.write_bytes(json.dumps(data).encode())
            run["rank_files_sha256"][path.name] = native.sha256(path.read_bytes())
        if mutate_run:
            mutate_run(node, run)
        (folder/f"run-node{node}.json").write_text(json.dumps(run), encoding="utf-8")


class AuditTest(unittest.TestCase):
    def audit(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            write_trace(Path(directory), **kwargs)
            return native.audit(directory)

    def test_complete_nccl_trace(self):
        summary = self.audit()
        self.assertEqual(summary["status"], native.COMPLETE)
        self.assertEqual(summary["events"], 40)
        self.assertEqual(summary["groups"]["tp"], [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(len(summary["rank_files_sha256"]), 8)
        self.assertTrue(summary["claims"]["native_nccl_trace"])
        self.assertFalse(summary["claims"]["e0_closed"])
        self.assertFalse(summary["claims"]["e6_computed"])

    def test_schema_2_needs_no_context_and_schema_1_is_refused(self):
        def downgrade(schema):
            def change(rank, data):
                data["schema"] = schema
                for row in data["events"]:
                    for key in ("module", "backward", "redistribution", "parameters", "edge"):
                        row.pop(key, None)
            return dict(mutate=change, mutate_run=lambda node, run: run.update(schema=schema))
        self.assertEqual(self.audit(**downgrade(2))["status"], native.COMPLETE)
        self.assertEqual(self.audit(**downgrade(1))["status"], "INCOMPLETE")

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
                data["events"].append(event(len(data["events"]), "99", "unresolved", None))
                data["unresolved"] = 1
        summary = self.audit(mutate=mutate)
        self.assertEqual(summary["unresolved"], 1)
        self.assertEqual(summary["status"], "INCOMPLETE")

    def test_foreign_group(self):
        def mutate(rank, data):
            if rank == 0:
                data["groups"]["tp_0"]["members"] = [2, 3]
                data["events"][1]["members"] = [2, 3]
        self.assertIn("invalid group membership", self.audit(mutate=mutate)["problems"][0])

    def test_failed_cross_check(self):
        def mutate(rank, data):
            data["dispatch_check"]["ordered_subset"] = rank != 5
        result = self.audit(smoke=True, backend="gloo", dispatch=True, mutate=mutate)
        self.assertIn("rank 5 failed the dispatch cross-check", result["problems"])


    def test_bad_rank_records_are_rejected_even_with_fresh_checksums(self):
        def patch_event(**fields):
            return lambda d: d["events"][1].update(fields)
        cases = {
            "empty": lambda d: d.update(events=[]),
            "invented_group": patch_event(group_name="nobody"),
            "wrong_label": patch_event(group="pp"),
            "no_step": lambda d: [e.update(step=None, phase=None) for e in d["events"]],
            "mixed_torch": lambda d: d.update(torch="other"),
            "truncated": lambda d: d["events"].pop(),
            "bad_size": patch_event(tensor_bytes=-20),
            "duplicate_index": patch_event(index=0),
            "unlabeled": patch_event(group="unlabeled"),
            "swapped": lambda d: d.update(run_id="another"),
            "cpu_device": lambda d: d.update(device=None),
            "unfinished": lambda d: d.update(trainer_completed=False),
            "wrong_local_rank": lambda d: d.update(local_rank=5),
            "dropped_rank_metadata": lambda d: d.pop("completed_steps"),
            "old_format": lambda d: d.update(schema=1),
            "phase": patch_event(phase="bogus"),
            "overrun": patch_event(step=2),
            "bad_shape": patch_event(shapes=[[-4]]),
            "cross_peer": patch_event(op="all_reduce", call="allreduce"),
            "no_messages": lambda d: d["events"][2].update(op="recv", call="recv"),
            "no_step_metadata": lambda d: d.update(completed_steps=0),
            "bad_members": patch_event(members=[0, 7]),
            "no_module": lambda d: d["events"][1].pop("module"),
            "no_placement": lambda d: d["events"][1].pop("redistribution"),
            "uneven_placement": lambda d: d["events"][1]["redistribution"].update(target=[]),
            "no_edge": lambda d: d["events"][2].pop("edge"),
            "wrong_edge": lambda d: d["events"][2]["edge"].update(end="recv"),
            "no_parameters": lambda d: d["events"][3].pop("parameters"),
            "empty_parameters": lambda d: d["events"][3].update(parameters=[]),
            "mixed_schema": lambda d: d.update(schema=2),
            "unregistered": patch_event(group_name=None, group="unresolved"),
        }
        for name, change in cases.items():
            with self.subTest(case=name):
                result = self.audit(mutate=lambda i, d: change(d) if i == 0 else None)
                self.assertEqual(result["status"], "INCOMPLETE")
                self.assertFalse(any(result["claims"].values()))

    def test_reject_bad_node(self):
        for changes in (dict(returncode=1), dict(status="TIMEOUT"), dict(node_rank=3),
                        dict(reference_sha="0"*40), dict(manifest_sha256="b"*64),
                        dict(e0_closed=True), dict(steps=0), dict(nproc_per_node=2),
                        dict(nnodes=0), dict(probe=None), dict(run_id=""), dict(completion_marker=False)):
            with self.subTest(field=next(iter(changes))):
                result = self.audit(mutate_run=lambda _, node: node.update(changes))
                self.assertEqual(result["status"], "INCOMPLETE")

    def test_mixed_nodes(self):
        self.assertEqual(self.audit(world=32, dense=True)["status"], native.COMPLETE)
        for changes in (dict(run_id="other"), dict(planlock_sha="d"*40),
                        dict(node_rank=0), dict(steps=2), dict(nproc_per_node=1)):
            with self.subTest(case=changes):
                result = self.audit(world=32, dense=True,
                                    mutate_run=lambda i, r: r.update(changes) if i == 2 else None)
                self.assertEqual(result["status"], "INCOMPLETE")

    def test_invalid_archive_cannot_leave_previous_success(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            write_trace(out)
            self.assertEqual(native.write_summary(out)["status"], native.COMPLETE)
            p = out / "rank1.json"
            original = p.read_bytes()
            for corrupt in (original + b" ", original[:-10], b'{"rank":1,"rank":1}'):
                p.write_bytes(corrupt)
                self.assertEqual(native.write_summary(out)["status"], "INCOMPLETE")
                saved = json.loads((out / "trace-summary.json").read_bytes())
                self.assertFalse(any(saved["claims"].values()))

    def test_empty_dispatch_cannot_pass(self):
        def empty(rank, record):
            record["dispatch_check"]["dispatch_events"] = 0

        result = self.audit(smoke=True, backend="gloo", dispatch=True, mutate=empty)
        self.assertEqual(result["status"], "INCOMPLETE")


class LauncherTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.out = Path(td.name) / "trace"
        self.args = native.argparse.Namespace(
            node_rank=0, nnodes=1, nproc_per_node=8, steps=1, timeout=120,
            run_id=None, pe="PE_moe", dispatch_check=False, cpu_smoke_test=False,
            output=self.out, reference_repo=Path(td.name)/"titan", network_interface=None,
            preflight_only=False)
        self.manifest = json.loads(native.DEFAULT_MANIFEST.read_bytes())
        patcher = mock.patch.object(native.moe, "git_head", side_effect=lambda repo, **kw:
                                    native.REFERENCE_SHA if repo.name == "titan" else "a"*40)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_topology(self):
        native.topology(self.args)
        for change in (dict(nnodes=0), dict(node_rank=1), dict(steps=0), dict(timeout=-1),
                       dict(nproc_per_node=7), dict(nnodes=2, nproc_per_node=4),
                       dict(dispatch_check=True), dict(run_id="../run")):
            args = native.argparse.Namespace(**{**vars(self.args), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                native.topology(args)

    def test_modified_manifest(self):
        self.manifest["pes"]["PE_moe"]["overrides"]["enable_sequence_parallel"] = False
        with self.assertRaises(ValueError):
            native.run(self.args, self.manifest)
        self.assertFalse(self.out.exists())

    def test_preflight_failure_and_retry(self):
        with mock.patch.object(native, "preflight", side_effect=RuntimeError("GPU count")), \
                mock.patch.object(native, "execute") as launch:
            result = native.run(self.args, self.manifest)
            self.assertEqual(result["status"], "LAUNCH_FAILED")
            self.assertIn("GPU count", (self.out / "log-node0.txt").read_text())
            self.assertRaises(ValueError, native.run, self.args, self.manifest)
            launch.assert_not_called()

    def test_preflight_only_never_trains(self):
        self.args.preflight_only = True
        with mock.patch.object(native, "preflight", return_value={}), \
                mock.patch.object(native, "collective_probe", return_value={}), \
                mock.patch.object(native, "execute") as launch:
            self.assertEqual(native.run(self.args, self.manifest)["status"], "PREFLIGHT_ONLY")
            launch.assert_not_called()
            self.assertEqual(native.audit(self.out)["status"], "INCOMPLETE")

    def test_timeout_keeps_report_and_log(self):
        self.args.cpu_smoke_test = True
        with mock.patch.object(native, "execute", side_effect=subprocess.TimeoutExpired("torchrun", 120)):
            result = native.run(self.args, self.manifest)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertEqual(result["returncode"], 124)
        self.assertIn("TIMEOUT", (self.out / "log-node0.txt").read_text())
        self.assertEqual(result, json.loads((self.out / "run-node0.json").read_bytes()))

    def test_empty_success_is_a_failure(self):
        self.args.cpu_smoke_test = True
        with mock.patch.object(native, "execute", return_value=0):
            self.assertEqual(native.run(self.args, self.manifest)["status"], "TRAINER_INCOMPLETE")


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

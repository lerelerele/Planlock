#!/usr/bin/env python3
"""Trace the collectives of one native TorchTitan training step of a frozen PE.

The trainer of the pinned reference checkout runs unmodified under
``e0_trace_entry``. Every rank records its process groups and collective calls.
``--audit`` merges the rank files without PyTorch. Neither step closes E0.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import e0_dense_multinode_validation as dense
import e0_nccl_validation as moe

REFERENCE_SHA = moe.REFERENCE_SHA
VALIDATORS = {"PE_moe": moe, "PE_dense": dense}
WORLD_SIZES = {"PE_moe": 8, "PE_dense": 32}
SMOKE_ARGUMENTS = ("--training.seq_len", "256")
COMPLETE = "NATIVE_NCCL_TRACE_COMPLETE"
SMOKE = "CPU_SMOKE_TEST_ONLY"


def runtime_env(reference_repo, directory, trace_dir, network_interface, smoke, check=False):
    env = os.environ.copy()
    env.update(LOG_RANK="0", PLANLOCK_TRACE_DIR=str(trace_dir), HF_HUB_OFFLINE="1",
               PYTORCH_ALLOC_CONF="expandable_segments:True")
    if network_interface:
        env["NCCL_SOCKET_IFNAME"] = env["GLOO_SOCKET_IFNAME"] = network_interface
    env.pop("PLANLOCK_TRACE_CPU", None)
    env.pop("PLANLOCK_TRACE_CHECK", None)
    if smoke:
        env.update(PLANLOCK_TRACE_CPU="1", OMP_NUM_THREADS="1")
    if check:
        env["PLANLOCK_TRACE_CHECK"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        directory, str(Path(__file__).resolve().parent), str(reference_repo),
        env.get("PYTHONPATH"))))
    return env


def command(pe_name, args, dump_folder):
    launcher = [sys.executable, "-m", "torch.distributed.run",
                f"--nproc_per_node={args.nproc_per_node}"]
    if args.nnodes == 1:
        launcher += ["--rdzv_backend=c10d", "--rdzv_endpoint=localhost:0"]
    else:
        address, separator, port = args.rdzv_endpoint.rpartition(":")
        if not separator or not address or not port.isdigit():
            raise ValueError("rendezvous endpoint must be HOST:PORT")
        launcher += [f"--nnodes={args.nnodes}", f"--node_rank={args.node_rank}",
                     f"--master_addr={address}", f"--master_port={port}"]
        if args.local_address:
            launcher.append(f"--local_addr={args.local_address}")
    trainer = ["--module", "planlock_e0_runtime", "--config", pe_name,
               "--training.disable_cuda_graphs", "--training.steps", str(args.steps),
               "--dump_folder", dump_folder]
    if args.cpu_smoke_test:
        trainer += SMOKE_ARGUMENTS
    return launcher + ["--local-ranks-filter=0", "--tee=3", "-m", "e0_trace_entry"] + trainer


def run(args, manifest):
    reference_repo = args.reference_repo.expanduser().resolve()
    planlock_repo = Path(__file__).resolve().parents[1]
    if moe.git_head(reference_repo, require_clean=True) != REFERENCE_SHA:
        raise ValueError("reference SHA mismatch")
    planlock_sha = moe.git_head(planlock_repo, require_clean=not args.cpu_smoke_test)
    validator = VALIDATORS[args.pe]
    pe = validator.validate_manifest(manifest)
    if args.nnodes * args.nproc_per_node != WORLD_SIZES[args.pe]:
        raise ValueError(f"{args.pe} needs {WORLD_SIZES[args.pe]} processes in total")
    output = moe.external_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("rank*.json")) or (output / f"run-node{args.node_rank}.json").exists():
        raise ValueError(f"output already holds a trace: {output}")
    with tempfile.TemporaryDirectory(prefix="planlock-e0-trace-") as directory:
        (Path(directory) / "planlock_e0_runtime.py").write_text(
            validator.runtime_module(pe), encoding="utf-8")
        started = time.monotonic()
        # Written straight to disk, so a hang or a timeout still leaves the log.
        log = output / f"log-node{args.node_rank}.txt"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command(args.pe, args, str(Path(directory) / "dump")), cwd=reference_repo,
                env=runtime_env(reference_repo, directory, output, args.network_interface,
                                args.cpu_smoke_test, args.dispatch_check),
                stdout=stream, stderr=subprocess.STDOUT, check=False, timeout=args.timeout)
    combined = log.read_text(encoding="utf-8", errors="replace")
    completed = result.returncode == 0 and "Training completed" in combined
    report = dict(status="TRAINER_COMPLETED" if completed else "TRAINER_FAILED", pe=args.pe,
                  planlock_sha=planlock_sha, reference_sha=REFERENCE_SHA,
                  manifest_sha256=hashlib.sha256(moe.canonical_bytes(manifest)).hexdigest(),
                  nnodes=args.nnodes, node_rank=args.node_rank,
                  nproc_per_node=args.nproc_per_node, steps=args.steps,
                  cpu_smoke_test=args.cpu_smoke_test, returncode=result.returncode,
                  duration_seconds=round(time.monotonic() - started, 3),
                  log_tail=combined[-8000:], e0_closed=False)
    (output / f"run-node{args.node_rank}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def audit(folder):
    """Merge every rank file of one trace. Pure Python."""
    folder = Path(folder)
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("run-node*.json"))]
    if not runs:
        raise ValueError("no run-node*.json in the trace folder")
    keys = ("pe", "planlock_sha", "reference_sha", "manifest_sha256", "steps", "cpu_smoke_test")
    if any({key: run[key] for key in keys} != {key: runs[0][key] for key in keys} for run in runs):
        raise ValueError("node reports disagree")
    first = runs[0]
    world_size = WORLD_SIZES[first["pe"]]
    ranks, digests = {}, {}
    for path in sorted(folder.glob("rank*.json")):
        data = json.loads(path.read_bytes())
        if data["schema"] != 3 or data["rank"] in ranks or path.name != f"rank{data['rank']}.json":
            raise ValueError(f"unexpected rank file {path.name}")
        ranks[data["rank"]] = data
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    problems = []
    if sorted(ranks) != list(range(world_size)):
        problems.append("missing ranks")
    if len(runs) != first["nnodes"] or any(run["status"] != "TRAINER_COMPLETED" for run in runs):
        problems.append("a node did not complete the trainer")
    counts, labels, unlabeled, unresolved = Counter(), {}, 0, 0
    for rank, data in sorted(ranks.items()):
        if data["world_size"] != world_size or data["steps"] != first["steps"]:
            problems.append(f"rank {rank} ran another configuration")
        if data["cpu_smoke_test"] != first["cpu_smoke_test"]:
            problems.append(f"rank {rank} disagrees on the smoke-test flag")
        check = data.get("dispatch_check")
        if check is not None and not check["ordered_subset"]:
            problems.append(f"rank {rank} failed the dispatch cross-check")
        if data["unresolved"] != sum(event["group"] == "unresolved" for event in data["events"]):
            problems.append(f"rank {rank} miscounts unresolved calls")
        unresolved += data["unresolved"]
        for name, group in data["groups"].items():
            for label in group["labels"]:
                labels.setdefault(label, set()).add(tuple(group["members"]))
        for event in data["events"]:
            known = data["groups"].get(event["group_name"])
            if known is not None and event["members"] != known["members"]:
                problems.append(f"rank {rank} event {event['index']} has foreign members")
            if known is not None and rank not in known["members"]:
                problems.append(f"rank {rank} called a group it does not belong to")
            unlabeled += event["group"] == "unlabeled"
            scope = "setup" if event["step"] is None else f"step{event['step']}"
            counts[(scope, event["phase"] or "", event["group"], event["op"], event["api"])] += 1
    backends = sorted({data["backend"] for data in ranks.values()})
    if unresolved:
        problems.append("calls without a registered group")
    smoke = first["cpu_smoke_test"]
    if not smoke and backends != ["nccl"]:
        problems.append("backend is not NCCL")
    status = "INCOMPLETE" if problems else SMOKE if smoke else COMPLETE
    return dict(
        status=status, problems=sorted(set(problems)), pe=first["pe"],
        planlock_sha=first["planlock_sha"], reference_sha=first["reference_sha"],
        manifest_sha256=first["manifest_sha256"], world_size=world_size, steps=first["steps"],
        backends=backends, torch=sorted({data["torch"] for data in ranks.values()}),
        events=sum(counts.values()), unresolved=unresolved, unlabeled=unlabeled,
        groups={label: sorted(map(list, members)) for label, members in sorted(labels.items())},
        calls=[dict(scope=key[0], phase=key[1], group=key[2], op=key[3], api=key[4], count=count)
               for key, count in sorted(counts.items())],
        rank_files_sha256=digests,
        claims=dict(native_nccl_trace=status == COMPLETE, seven_fields_reconciled=False,
                    e6_computed=False, e0_closed=False))


def write_summary(folder):
    summary = audit(folder)
    target = Path(folder) / "trace-summary.json"
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, help="merge an existing trace folder and exit")
    parser.add_argument("--reference-repo", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).resolve().parents[1] / "e0-manifest-candidate.json")
    parser.add_argument("--pe", choices=sorted(VALIDATORS))
    parser.add_argument("--output", type=Path, help="new folder outside the Planlock checkout")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--nproc-per-node", type=int)
    parser.add_argument("--rdzv-endpoint")
    parser.add_argument("--network-interface")
    parser.add_argument("--local-address")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--cpu-smoke-test", action="store_true",
                        help="CPU and Gloo rehearsal with a replaced attention kernel; never evidence")
    parser.add_argument("--dispatch-check", action="store_true",
                        help="smoke test only: compare with a dispatch-mode observer. PE_dense "
                             "cannot use it, because its mask builder requires torch.compile")
    args = parser.parse_args(argv)
    if args.dispatch_check and not args.cpu_smoke_test:
        parser.error("--dispatch-check needs --cpu-smoke-test")
    try:
        if args.audit:
            summary = write_summary(moe.external_output(args.audit))
        else:
            if not (args.reference_repo and args.pe and args.output):
                parser.error("--reference-repo, --pe and --output are required")
            if args.nnodes > 1 and not args.rdzv_endpoint:
                parser.error("--rdzv-endpoint is required with several nodes")
            if args.nproc_per_node is None:
                args.nproc_per_node = WORLD_SIZES[args.pe] // args.nnodes
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            report = run(args, manifest)
            if report["status"] != "TRAINER_COMPLETED":
                print(report["log_tail"], file=sys.stderr)
                return 2
            if args.nnodes > 1:
                print(json.dumps({key: value for key, value in report.items() if key != "log_tail"}, indent=2))
                return 0
            summary = write_summary(args.output.expanduser().resolve())
    except (json.JSONDecodeError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in summary.items() if key != "rank_files_sha256"},
                     indent=2, ensure_ascii=False))
    return 0 if summary["status"] in (COMPLETE, SMOKE) else 2


if __name__ == "__main__":
    raise SystemExit(main())

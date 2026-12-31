#!/usr/bin/env python3
"""Run the pinned TorchTitan trainer or audit its recorded collective calls."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import e0_dense_multinode_validation as dense
import e0_nccl_validation as moe
from e0_trace_audit import audit, write_summary
from e0_trace_format import (COMPLETE, MANIFEST_DIGEST, SCHEMA, SMOKE, WORLD_SIZES,
                             sha256, write_json)

REFERENCE_SHA = moe.REFERENCE_SHA
VALIDATORS = {"PE_moe": moe, "PE_dense": dense}
SMOKE_ARGUMENTS = ("--training.seq_len", "256")
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "e0-manifest-candidate.json"


def topology(args):
    if min(args.nnodes, args.nproc_per_node, args.steps, args.timeout) < 1:
        raise ValueError("nodes, processes, steps and timeout must be positive")
    if not 0 <= args.node_rank < args.nnodes:
        raise ValueError("node rank outside the job")
    if args.nnodes * args.nproc_per_node != WORLD_SIZES[args.pe]:
        raise ValueError(f"{args.pe} needs {WORLD_SIZES[args.pe]} processes")
    if args.pe == "PE_moe" and args.nnodes != 1:
        raise ValueError("PE_moe requires one node with eight processes")
    if args.dispatch_check and (not args.cpu_smoke_test or args.pe != "PE_moe"):
        raise ValueError("dispatch check is only supported for PE_moe CPU smoke tests")
    if args.nnodes > 1:
        endpoint(args.rdzv_endpoint)
        if not args.run_id:
            raise ValueError("provide the same fresh --run-id on all nodes")
    if args.run_id and not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.run_id):
        raise ValueError("invalid run ID")


def endpoint(value):
    host, sep, port = (value or "").rpartition(":")
    if not sep or not host.strip() or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("rendezvous endpoint must be HOST:PORT with port 1..65535")
    return host, port


def check_manifest(pe_name, manifest):
    if sha256(moe.canonical_bytes(manifest)) != MANIFEST_DIGEST:
        raise ValueError("unexpected E0 manifest contents")
    return VALIDATORS[pe_name].validate_manifest(manifest)


def probe_cuda(expected):
    """Run in a short-lived process so the trainer inherits no CUDA contexts."""
    import torch

    if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        raise RuntimeError("CUDA and NCCL must both be available")
    if torch.cuda.device_count() != expected:
        raise RuntimeError(f"expected {expected} visible CUDA devices, saw {torch.cuda.device_count()}")
    devices = []
    for i in range(expected):
        props = torch.cuda.get_device_properties(i)
        if torch.ones(1, device=f"cuda:{i}").item() != 1:
            raise RuntimeError(f"CUDA device {i} failed a tensor operation")
        identifier = getattr(props, "uuid", None)
        devices.append(dict(name=props.name, memory_bytes=props.total_memory,
                            id=sha256(str(identifier).encode()) if identifier else None))
    ids = [d["id"] for d in devices if d["id"]]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate visible CUDA device")
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                nccl=list(torch.cuda.nccl.version()), devices=devices)


def preflight(args, reference_repo):
    if args.cpu_smoke_test:
        return None
    for name in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE"):
        if os.environ.get(name, "0").lower() not in ("0", "false", ""):
            raise ValueError(f"unset {name} for the native run")
    source = (
        "import sys, json; sys.path.insert(0,sys.argv[1]); "
        "from e0_native_trace import probe_cuda; "
        "print(json.dumps(probe_cuda(int(sys.argv[2]))))"
    )
    result = subprocess.run([sys.executable, "-c", source, str(Path(__file__).resolve().parent),
                             str(args.nproc_per_node)], cwd=reference_repo, capture_output=True,
                            text=True, timeout=min(args.timeout, 120))
    if result.returncode:
        raise RuntimeError("GPU preflight failed: " + result.stderr[-1800:])
    return json.loads(result.stdout)


def runtime_env(reference_repo, directory, trace_dir, network_interface, smoke, check=False):
    env = os.environ.copy()
    env.update(LOG_RANK="0", PLANLOCK_TRACE_DIR=str(trace_dir), HF_HUB_OFFLINE="1",
               PYTORCH_ALLOC_CONF="expandable_segments:True")
    env.setdefault("HF_HOME", str(Path(directory) / "hf"))
    env.setdefault("HF_DATASETS_CACHE", str(Path(directory) / "hf" / "datasets"))
    if network_interface:
        env["NCCL_SOCKET_IFNAME"] = env["GLOO_SOCKET_IFNAME"] = network_interface
    env.pop("PLANLOCK_TRACE_CPU", None)
    env.pop("PLANLOCK_TRACE_CHECK", None)
    if smoke:
        if os.name == "nt":
            env.setdefault("USE_LIBUV", "0")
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
        address, port = endpoint(args.rdzv_endpoint)
        launcher += [f"--nnodes={args.nnodes}", f"--node_rank={args.node_rank}",
                     f"--master_addr={address}", f"--master_port={port}"]
        if args.local_address:
            launcher.append(f"--local_addr={args.local_address}")
    if os.name == "nt":
        launcher.append("--signals-to-handle=SIGTERM,SIGINT")
    if getattr(args, "run_id", None):
        launcher.append(f"--rdzv_id={args.run_id}")
    if getattr(args, "output", None):
        logs = args.output.expanduser().resolve() / f"torchrun-node{args.node_rank}"
        launcher.append(f"--log-dir={logs}")
    trainer = ["--module", "planlock_e0_runtime", "--config", pe_name,
               "--training.disable_cuda_graphs", "--training.steps", str(args.steps),
               "--dump_folder", dump_folder]
    if args.cpu_smoke_test:
        trainer += SMOKE_ARGUMENTS
    return launcher + ["--local-ranks-filter=0", "--tee=3", "-m", "e0_trace_entry"] + trainer


def execute(cmd, cwd, env, stream, timeout):
    """Stop only this invocation's torchrun workers if its deadline expires."""
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                          start_new_session=os.name == "posix") as child:
        try:
            return child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if os.name == "posix":
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        pass
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif os.name == "nt" and child.poll() is None:
                subprocess.run(["taskkill.exe", "/pid", str(child.pid), "/T", "/F"],
                               stdout=stream, stderr=subprocess.STDOUT, check=False)
            if child.poll() is None:
                child.kill()
            raise


def collective_probe(args, reference_repo, output, *, cpu_test=False):
    """Use a separate local rendezvous, independent of the trainer and trace."""
    count = args.nproc_per_node
    backend = "gloo" if cpu_test else "nccl"
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={count}",
           "--rdzv_backend=c10d", "--rdzv_endpoint=localhost:0", "--max_restarts=0"]
    if os.name == "nt":
        cmd.append("--signals-to-handle=SIGTERM,SIGINT")
    if cpu_test:
        cmd += ["--no_python", sys.executable, "-c", "from e0_trace_probe import check; check('gloo')"]
    else:
        cmd += [str(Path(__file__).with_name("e0_trace_probe.py"))]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parent),
                                                     env.get("PYTHONPATH"))))
    log = output / f"probe-node{args.node_rank}.txt"
    with log.open("x", encoding="utf-8") as stream:
        rc = execute(cmd, reference_repo, env, stream, min(args.timeout, 150))
    total = count * (count + 1) // 2
    marker = f"PLANLOCK_PROBE_OK backend={backend} ranks={count} sum={total}"
    if rc or marker not in log.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(f"local {backend} all_reduce failed, check {log.name}")
    return dict(backend=backend, ranks=count, total=total)


def run(args, manifest):
    topology(args)
    pe = check_manifest(args.pe, manifest)
    reference_repo = args.reference_repo.expanduser().resolve()
    planlock_repo = Path(__file__).resolve().parents[1]
    if moe.git_head(reference_repo, require_clean=True) != REFERENCE_SHA:
        raise ValueError("reference SHA mismatch")
    planlock_sha = moe.git_head(planlock_repo, require_clean=not args.cpu_smoke_test)
    output = moe.external_output(args.output)
    if output.is_relative_to(reference_repo):
        raise ValueError("output must be outside the reference checkout")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"output must be an empty attempt directory: {output}")
    args.run_id = args.run_id or uuid.uuid4().hex
    report = dict(schema=SCHEMA, status="PREPARING", pe=args.pe, run_id=args.run_id,
                  planlock_sha=planlock_sha, reference_sha=REFERENCE_SHA,
                  manifest_sha256=MANIFEST_DIGEST, nnodes=args.nnodes, node_rank=args.node_rank,
                  nproc_per_node=args.nproc_per_node, steps=args.steps,
                  cpu_smoke_test=args.cpu_smoke_test, dispatch_check=args.dispatch_check,
                  e0_closed=False, returncode=None, rank_files_sha256={})
    path = output / f"run-node{args.node_rank}.json"
    log = output / f"log-node{args.node_rank}.txt"
    started = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        write_json(path, report)
        try:
            report["probe"] = preflight(args, reference_repo)
            if not args.cpu_smoke_test:
                report["probe"]["local_collective"] = collective_probe(args, reference_repo, output)
            if args.preflight_only:
                report.update(status="PREFLIGHT_ONLY", returncode=0)
            else:
                report["status"] = "TRAINER_RUNNING"
                write_json(path, report)
                with tempfile.TemporaryDirectory(prefix="planlock-e0-trace-") as directory:
                    (Path(directory) / "planlock_e0_runtime.py").write_text(
                        VALIDATORS[args.pe].runtime_module(pe), encoding="utf-8")
                    env = runtime_env(reference_repo, directory, output, args.network_interface,
                                      args.cpu_smoke_test, args.dispatch_check)
                    env["PLANLOCK_RUN_ID"] = args.run_id
                    rc = execute(command(args.pe, args, str(Path(directory) / "dump")),
                                 reference_repo, env, stream, args.timeout)
                    report.update(status="TRAINER_COMPLETED" if rc == 0 else "TRAINER_FAILED",
                                  returncode=rc)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            report.update(status="TIMEOUT" if timed_out else "INTERRUPTED",
                          returncode=124 if timed_out else 130)
            print(report["status"], str(exc), file=stream)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            report.update(status="LAUNCH_FAILED", returncode=1)
            print(f"{type(exc).__name__}: {exc}", file=stream)
    report["duration_seconds"] = round(time.monotonic() - started, 3)
    combined = log.read_text(encoding="utf-8", errors="replace")
    report["log_tail"] = combined[-8000:]
    report["completion_marker"] = "Training completed" in combined
    start = args.node_rank * args.nproc_per_node
    for rank in range(start, start + args.nproc_per_node):
        target = output / f"rank{rank}.json"
        if target.is_file():
            report["rank_files_sha256"][target.name] = sha256(target.read_bytes())
    if report["status"] == "TRAINER_COMPLETED":
        # LOG_RANK=0 only guarantees the log message on the coordinator.
        if (len(report["rank_files_sha256"]) != args.nproc_per_node or
                (args.node_rank == 0 and not report["completion_marker"])):
            report["status"] = "TRAINER_INCOMPLETE"
    write_json(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, help="merge an existing trace folder and exit")
    parser.add_argument("--reference-repo", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=DEFAULT_MANIFEST)
    parser.add_argument("--pe", choices=sorted(VALIDATORS))
    parser.add_argument("--output", type=Path, help="new folder outside the Planlock checkout")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--nproc-per-node", type=int)
    parser.add_argument("--rdzv-endpoint")
    parser.add_argument("--network-interface")
    parser.add_argument("--local-address")
    parser.add_argument("--run-id", help="unique job ID shared across nodes, generated for one node")
    parser.add_argument("--preflight-only", action="store_true", help="probe the GPU setup without training")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--cpu-smoke-test", action="store_true",
                        help="CPU and Gloo rehearsal with a replaced attention kernel; never evidence")
    parser.add_argument("--dispatch-check", action="store_true",
                        help="smoke test only: compare with a dispatch-mode observer. PE_dense "
                             "cannot use it, because its mask builder requires torch.compile")
    args = parser.parse_args(argv)
    if args.preflight_only and (args.cpu_smoke_test or args.audit):
        parser.error("--preflight-only needs a native configuration")
    try:
        if args.audit:
            summary = write_summary(moe.external_output(args.audit))
        else:
            if not (args.reference_repo and args.pe and args.output):
                parser.error("--reference-repo, --pe and --output are required")
            if args.nnodes < 1:
                parser.error("--nnodes must be positive")
            if args.nproc_per_node is None:
                args.nproc_per_node = WORLD_SIZES[args.pe] // args.nnodes
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            report = run(args, manifest)
            if report["status"] == "PREFLIGHT_ONLY":
                print(json.dumps(report, indent=2))
                return 0
            if report["status"] != "TRAINER_COMPLETED":
                print(report["status"], report["log_tail"], file=sys.stderr)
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

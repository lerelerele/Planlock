"""Native trace file format shared by the worker, launcher and offline audit."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

# Schema 3 adds module, placement, parameter and pipeline-edge context to schema 2.
SCHEMA = 3
SUPPORTED_SCHEMAS = (2, 3)
WORLD_SIZES = {"PE_moe": 8, "PE_dense": 32}
MANIFEST_DIGEST = "5fab96c2a14b9858179082ca7f5a26ebe6bc051f08da4c1d7d98d24fee357af2"
COMPLETE = "NATIVE_NCCL_TRACE_COMPLETE"
SMOKE = "CPU_SMOKE_TEST_ONLY"
ALIASES = {"allreduce": "all_reduce", "allgather": "all_gather", "alltoall": "all_to_all",
           "recv_anysource": "recv", "monitored_barrier": "barrier"}
SUFFIXES = ("_coalesced", "_into_tensor", "_tensor", "_single", "_base")


def kind_of(name):
    """Canonical collective for a ProcessGroup method or c10d operator name."""
    name = name.strip("_")
    changed = True
    while changed:
        changed = False
        for suffix in SUFFIXES:
            if name.endswith(suffix):
                name, changed = name[:-len(suffix)], True
    return ALIASES.get(name, name)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    """Expose the complete file in a single rename, even for large traces."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                     dir=path.parent, prefix=".trace-") as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, indent=1, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

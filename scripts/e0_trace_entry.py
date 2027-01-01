"""Run the unmodified TorchTitan trainer while recording every c10d collective.

Launched per rank as ``python -m e0_trace_entry <torchtitan.train arguments>``
by ``e0_native_trace.py``. Each rank writes ``rank<N>.json`` under
``PLANLOCK_TRACE_DIR`` with its process-group registry (c10d name, owning
one-dimensional meshes, global members) and one record per collective call.
The record is a logical call log. It is not traffic, timing or memory.

Each record also carries what §1.1 needs beyond the call itself, when it applies:
``module`` (innermost module that issued the call, or whose forward created the
autograd node being differentiated), ``backward`` (that node), ``redistribution``
(DTensor placements before and after) and ``parameters`` (what an FSDP buffer packs).

Calls are intercepted at the two Python entry points every collective passes
through: the methods of ``ProcessGroup`` and the ``_c10d_functional`` operators.
No dispatch mode is active during a normal run, because ``torch.compile`` (used
by FlexAttention) does not support one. ``PLANLOCK_TRACE_CHECK=1`` adds a
dispatch-mode observer and compares both call sequences. Use it only on the CPU
smoke test (``PLANLOCK_TRACE_CPU=1``), which replaces FlexAttention and is never
NCCL evidence.
"""
import inspect
import json
import os
import sys
import threading
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

from e0_trace_format import SCHEMA, kind_of, write_json

GROUP_METHODS = (
    "allreduce", "allreduce_coalesced", "_allgather_base", "allgather", "allgather_coalesced",
    "allgather_into_tensor_coalesced", "all_gather_single", "all_gather_single_coalesced",
    "_reduce_scatter_base", "reduce_scatter", "reduce_scatter_tensor_coalesced",
    "reduce_scatter_single", "reduce_scatter_single_coalesced", "alltoall_base", "alltoall",
    "all_to_all_single", "send", "recv", "recv_anysource", "broadcast", "reduce", "gather",
    "gather_into_tensor", "gather_single", "scatter", "barrier", "monitored_barrier",
)
FUNCTIONAL_SKIPPED = {"wait_tensor", "_wrap_tensor_autograd"}
STACK_ROOTS = ("/torchtitan/", "/torch/distributed/")
STACK_DEPTH = 12

events = []
checked = []
state = dict(step=None, phase=None, dims=None, written=False, trained=False, completed_steps=0,
             parts=list)
lock = threading.Lock()
context = threading.local()
module_names = {}
forwards = []  # (first sequence number, last sequence number, module) on the main thread


def tensors_of(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in tensors_of(item)]
    return []


def payload_of(args):
    """Input tensors. Calls shaped (output, input, ...) carry the input second."""
    found = [tensors_of(value) for value in args[:2]]
    if len(found) == 2 and found[0] and found[1]:
        return found[1]
    return next((item for item in map(tensors_of, args) if item), [])


def call_sites():
    """Innermost frames inside TorchTitan or torch.distributed, as path:line:function."""
    sites = []
    for frame in reversed(traceback.extract_stack()[:-3]):
        path = frame.filename.replace("\\", "/")
        for root in STACK_ROOTS:
            if root in path:
                sites.append(f"{root.strip('/')}/{path.rsplit(root, 1)[1]}:{frame.lineno}:{frame.name}")
                break
        if len(sites) == STACK_DEPTH:
            break
    return sites


def stack_of(name):
    if not hasattr(context, name):
        setattr(context, name, [])
    return getattr(context, name)


def module_name(module):
    if id(module) not in module_names:
        for part in state["parts"]():
            module_names.update((id(child), name) for name, child in part.named_modules())
    return module_names.get(id(module))


def track_modules():
    """Keep the module stack, and the autograd sequence range of every forward."""
    hooks = torch.nn.modules.module

    def enter(module, args):
        stack_of("modules").append((module_name(module), torch.autograd._get_sequence_nr()))

    def leave(module, args, output):
        name, first = stack_of("modules").pop()
        if name is not None and threading.current_thread() is threading.main_thread():
            forwards.append((first, torch.autograd._get_sequence_nr(), name))
    hooks.register_module_forward_pre_hook(enter)
    hooks.register_module_forward_hook(leave, always_call=True)


def current_module():
    """Module name and, during differentiation, the autograd node being evaluated."""
    node = torch._C._current_autograd_node()
    running = [name for name, _ in stack_of("modules") if name is not None]
    if running:  # A forward, or a forward recomputed inside the backward.
        return running[-1], None
    if node is None:
        return None, None
    number = node._sequence_nr()
    found = min(((last - first, name) for first, last, name in forwards if first <= number < last),
                default=(None, None))
    return found[1], node.name()


def track_placements():
    """Record DTensor specs around every redistribution, implicit ones included."""
    import torch.distributed.tensor._api as api
    import torch.distributed.tensor._dispatch as dispatch
    import torch.distributed.tensor._redistribute as redistribute
    original = redistribute.redistribute_local_tensor

    def traced(local_tensor, current_spec, target_spec, **kwargs):
        stack = stack_of("placements")
        stack.append(dict(mesh=list(current_spec.mesh.mesh_dim_names or ()),
                          source=[str(p) for p in current_spec.placements],
                          target=[str(p) for p in target_spec.placements],
                          shape=list(current_spec.shape)))
        try:
            return original(local_tensor, current_spec, target_spec, **kwargs)
        finally:
            stack.pop()
    for namespace in (api, dispatch, redistribute):
        namespace.redistribute_local_tensor = traced


def track_parameters():
    """Name the parameters that each FSDP buffer packs."""
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
    import torch.distributed.fsdp._fully_shard._fsdp_param_group as group

    def wrap_buffer(name):
        original = getattr(group, name)

        def traced(fsdp_params, *args, **kwargs):
            stack = stack_of("parameters")
            stack.append([dict(name=p._param_fqn, shape=list(p._orig_size)) for p in fsdp_params])
            try:
                return original(fsdp_params, *args, **kwargs)
            finally:
                stack.pop()
        setattr(group, name, traced)
    assert FSDPParamGroup.__module__ == group.__name__
    wrap_buffer("foreach_all_gather")
    wrap_buffer("foreach_reduce")
    # A gradient still partial over TP is reduced here, before FSDP packs it.
    from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
    inner = FSDPParam._get_grad_inner_tensor

    def traced_inner(self, *args, **kwargs):
        stack = stack_of("parameters")
        stack.append([dict(name=self._param_fqn, shape=list(self._orig_size))])
        try:
            return inner(self, *args, **kwargs)
        finally:
            stack.pop()
    FSDPParam._get_grad_inner_tensor = traced_inner


def track_edges():
    """Tag every pipeline tensor with its direction and virtual stage."""
    from torch.distributed.pipelining.stage import _PipelineStageBase

    def wrap_ops(name, direction, end):
        original = getattr(_PipelineStageBase, name)

        def traced(self, *args, **kwargs):
            operations = original(self, *args, **kwargs)
            for operation in operations:
                operation.tensor._planlock_edge = dict(direction=direction, end=end,
                                                       stage=self.stage_index)
            return operations
        setattr(_PipelineStageBase, name, traced)
    for direction, short in (("activation", "fwd"), ("cotangent", "bwd")):
        for end in ("send", "recv"):
            wrap_ops(f"get_{short}_{end}_ops", direction, end)


def call_context():
    module, node = current_module()
    row = dict(module=module, backward=node)
    for key, name in (("redistribution", "placements"), ("parameters", "parameters")):
        if stack_of(name):
            row[key] = stack_of(name)[-1]
    return row


def record(api, name, group_name, args):
    payload = payload_of(args)
    names = [value for value in args if isinstance(value, str)]
    row = dict(op=kind_of(name), api=api, call=name, group_name=group_name,
               step=state["step"], phase=state["phase"],
               shapes=[list(t.shape) for t in payload],
               dtypes=[str(t.dtype).removeprefix("torch.") for t in payload],
               tensor_bytes=sum(t.numel() * t.element_size() for t in payload),
               sites=call_sites(), **call_context())
    if api == "functional" and len(names) > 1:
        row["reduction"] = names[0]
    edge = getattr(payload[0], "_planlock_edge", None) if payload else None
    if edge:
        row["edge"] = edge
    with lock:
        row["index"] = len(events)
        events.append(row)


def patch_groups():
    """Legacy path: every torch.distributed function ends in a ProcessGroup method."""
    for method in GROUP_METHODS:
        original = getattr(dist.ProcessGroup, method, None)
        if original is None:
            continue

        def traced(self, *args, _original=original, _method=method, **kwargs):
            record("c10d", _method, str(self.group_name), args or tuple(kwargs.values()))
            return _original(self, *args, **kwargs)
        setattr(dist.ProcessGroup, method, traced)


class FunctionalOperator:
    """Stands in for one ``torch.ops._c10d_functional`` packet and records its calls."""

    def __init__(self, name, packet):
        self._name, self._packet = name, packet

    def __call__(self, *args, **kwargs):
        names = [value for value in args if isinstance(value, str)]
        name = kwargs.get("group_name", names[-1] if names else None)
        record("functional", self._name, name, args or tuple(kwargs.values()))
        return self._packet(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._packet, name)


def patch_functional():
    """Functional path: DTensor and TorchTitan call these operators by name."""
    import torch.distributed._functional_collectives  # noqa: F401  registers the operators
    namespace = torch.ops._c10d_functional
    for name in sorted(torch._C._dispatch_get_all_op_names()):
        if not name.startswith("_c10d_functional::"):
            continue
        short = name.split("::", 1)[1].split(".", 1)[0]
        if short in FUNCTIONAL_SKIPPED or isinstance(getattr(namespace, short), FunctionalOperator):
            continue
        setattr(namespace, short, FunctionalOperator(short, getattr(namespace, short)))


def observer():
    """Independent dispatch-mode observer for the CPU cross-check."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            name = name[:-len(".default")] if name.endswith(".default") else name
            space, _, short = name.partition(".")
            if space in ("c10d", "_c10d_functional") and short not in FUNCTIONAL_SKIPPED:
                group_name = None
                for value in args:
                    if isinstance(value, torch.ScriptObject):
                        try:
                            group_name = str(dist.ProcessGroup.unbox(value).group_name)
                            break
                        except RuntimeError:
                            continue
                if group_name is None:
                    names = [value for value in args if isinstance(value, str)]
                    group_name = names[-1] if names else None
                kind = kind_of(short)
                # The barrier operator carries its device list as a tensor.
                payload = [] if kind == "barrier" else payload_of(args)
                with lock:
                    checked.append([kind, group_name, [list(t.shape) for t in payload]])
            return func(*args, **(kwargs or {}))
    return Observe()


def registry():
    """Every process group this rank created, labelled by the meshes that own it."""
    world = dist.distributed_c10d._world
    labels = {}
    dims = state["dims"]
    if dims is not None:
        for label, mesh in sorted(dims.get_all_one_dimensional_meshes().items()):
            labels.setdefault(str(mesh.get_group().group_name), []).append(label)
    labels.setdefault(str(dist.group.WORLD.group_name), []).append("world")
    return {str(name): dict(labels=labels.get(str(name), []),
                            members=sorted(world.pg_group_ranks[group]))
            for group, name in world.pg_names.items()}


def summarize(groups, rows):
    """Attach labels and members, and count calls no registered group explains."""
    unresolved = 0
    for row in rows:
        known = groups.get(row["group_name"])
        row["group"] = ("+".join(known["labels"]) or "unlabeled") if known else "unresolved"
        row["members"] = known["members"] if known else None
        unresolved += known is None
    return unresolved


def wrap(cls, method, phase, counts_step=False):
    original = getattr(cls, method)

    def traced(self, *args, **kwargs):
        previous = state["phase"]
        if counts_step:
            state["step"] = (state["step"] or 0) + 1
        state["phase"] = phase
        try:
            result = original(self, *args, **kwargs)
            if counts_step:
                state["completed_steps"] += 1
            return result
        finally:
            state["phase"] = "after_step" if counts_step else previous
    setattr(cls, method, traced)


def install():
    from torchtitan.distributed.parallel_dims import ParallelDims
    from torchtitan.trainer import Trainer
    patch_groups()
    patch_functional()
    track_modules()
    track_placements()
    track_parameters()
    track_edges()
    step = Trainer.train_step

    def train_step(self, *args, **kwargs):
        state["parts"] = lambda: self.model_parts
        return step(self, *args, **kwargs)
    Trainer.train_step = train_step
    build = ParallelDims.build_mesh

    def build_mesh(self, *args, **kwargs):
        state["dims"] = self
        return build(self, *args, **kwargs)
    ParallelDims.build_mesh = build_mesh
    wrap(Trainer, "train_step", "step_other", counts_step=True)
    wrap(Trainer, "forward_backward_step", "forward_backward")
    train, close = Trainer.train, Trainer.close

    def traced_train(self, *args, **kwargs):
        result = train(self, *args, **kwargs)
        state["trained"] = True
        return result

    Trainer.train = traced_train

    def traced_close(self, *args, **kwargs):
        try:
            dump()
        finally:
            close(self, *args, **kwargs)
    Trainer.close = traced_close


def dump():
    """Write once, from Trainer.close, while the process groups still exist."""
    if state["written"]:
        return
    state["written"] = True
    rank = int(os.environ["RANK"])
    groups = registry()
    with lock:
        rows = [dict(row) for row in events]
        seen = list(checked)
    unresolved = summarize(groups, rows)
    smoke = os.environ.get("PLANLOCK_TRACE_CPU") == "1"
    report = dict(schema=SCHEMA, rank=rank, world_size=int(os.environ["WORLD_SIZE"]),
                  run_id=os.environ["PLANLOCK_RUN_ID"], node_rank=int(os.environ["GROUP_RANK"]),
                  local_rank=int(os.environ["LOCAL_RANK"]),
                  device=None if smoke else torch.cuda.current_device(),
                  trainer_completed=state["trained"], completed_steps=state["completed_steps"],
                  backend=dist.get_backend(), torch=torch.__version__,
                  cpu_smoke_test=smoke,
                  steps=state["step"], groups=groups, unresolved=unresolved, events=rows)
    if os.environ.get("PLANLOCK_TRACE_CHECK") == "1":
        # DTensor issues some collectives from inside its own dispatch handler, where no
        # mode can observe them. The observer must therefore see an ordered subset.
        mine = iter([row["op"], row["group_name"], row["shapes"]] for row in rows)
        report["dispatch_check"] = dict(dispatch_events=len(seen), recorded_events=len(rows),
                                        ordered_subset=all(item in mine for item in seen))
    target = Path(os.environ["PLANLOCK_TRACE_DIR"]) / f"rank{rank}.json"
    if target.exists():
        raise FileExistsError(target)
    write_json(target, report)


class CpuDevice:
    """Stands in for torch.cuda where the trainer only reads device statistics."""

    def __getattr__(self, name):
        if name == "current_device":
            return lambda *args, **kwargs: 0
        if hasattr(torch.cpu, name):
            return getattr(torch.cpu, name)
        if name == "get_device_name":
            return lambda *args, **kwargs: "cpu"
        if name == "get_device_properties":
            return lambda *args, **kwargs: type("Properties", (), {"total_memory": 1})()
        if name == "memory_stats":
            return lambda *args, **kwargs: {}
        return lambda *args, **kwargs: 0


def force_cpu():
    """Smoke-test path for machines without CUDA. Its output is never NCCL evidence.

    FlexAttention has no CPU backward, so its kernel is replaced by causal scaled
    dot-product attention. Attention internals carry no collective.
    """
    import torchtitan.tools.utils as utils
    utils.device_type, utils.device_module = "cpu", CpuDevice()
    import torchtitan.distributed.parallel_dims as parallel_dims
    parallel_dims.device_type = "cpu"
    from torchtitan.models.common.attention import FlexAttention

    # The sharding configuration addresses the three inputs by these names.
    def forward(self, q_BLNH, k_BLNH, v_BLNH, *, scale=None, enable_gqa=False,
                out_transform=None, **kwargs):
        if out_transform is not None:
            raise NotImplementedError("out_transform is not covered by the CPU smoke test")
        out = torch.nn.functional.scaled_dot_product_attention(
            q_BLNH.transpose(1, 2), k_BLNH.transpose(1, 2), v_BLNH.transpose(1, 2),
            is_causal=True, scale=scale, enable_gqa=enable_gqa)
        return out.transpose(1, 2)
    FlexAttention.forward = forward
    # Gloo has no premultiplied sum. FSDP then issues the same reduce-scatter with a
    # plain sum and divides locally.
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    factors = collectives._get_gradient_divide_factors

    def plain_sum(*args, **kwargs):
        names = list(inspect.signature(factors).parameters)
        bound = dict(zip(names, args), **kwargs)
        bound["force_sum_reduction_for_comms"] = True
        return factors(**bound)
    collectives._get_gradient_divide_factors = plain_sum


def main():
    cpu = os.environ.get("PLANLOCK_TRACE_CPU") == "1"
    check = os.environ.get("PLANLOCK_TRACE_CHECK") == "1"
    if check and not cpu:
        raise SystemExit("PLANLOCK_TRACE_CHECK needs PLANLOCK_TRACE_CPU: torch.compile "
                         "does not run under a dispatch mode")
    if cpu:
        force_cpu()
    from torchtitan import train
    install()
    sys.argv[0] = "torchtitan.train"
    if check:
        with observer():
            train.main()
    else:
        train.main()


if __name__ == "__main__":
    main()

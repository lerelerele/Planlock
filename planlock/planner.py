"""Build bounded candidates, then select only from measured, currently feasible plans."""

import math
import os
from dataclasses import asdict, dataclass

from .models import MIB, require

GPU_MARGIN = 1152
RAM_MARGIN = 3072


@dataclass(frozen=True)
class Plan:
    layers: int
    devices: tuple
    proportions: tuple
    gpu_cache: int
    ram_cache: int
    ram_need: int
    gpu_need: tuple
    commit_need: int

    @property
    def label(self):
        if not self.devices:
            return "CPU"
        device = "+".join(self.devices)
        if self.gpu_cache:
            return f"{device} · expertos {self.gpu_cache}/{self.ram_cache} MiB en GPU/RAM"
        return f"{device} · {self.layers} capas"

    def record(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    def args(self, opts):
        args = ["--gpu-layers", str(self.layers)]
        if "--fit" in opts:
            args.extend(["--fit", "off"])
        if "--load-mode" in opts:
            args.extend(["--load-mode", "mmap" if self.gpu_cache else "none"])
        if "--device" in opts:
            args.extend(["--device", ",".join(self.devices) or "none"])
        if self.proportions:
            args.extend(
                ["--split-mode", "layer", "--tensor-split", ",".join(map(str, self.proportions))]
            )
        if self.gpu_cache:
            args.extend(
                [
                    "--cpu-moe",
                    "--moe-cache-mib",
                    str(self.gpu_cache),
                    "--moe-cache-host-mib",
                    str(self.ram_cache),
                ]
            )
        return args


def fits(plan, host):
    free = {d.name: d.free for d in host.devices}
    return (
        plan.ram_need <= host.ram.free
        and plan.commit_need <= host.ram.commit
        and all(n <= free.get(name, 0) for name, n in zip(plan.devices, plan.gpu_need, strict=True))
        and all(
            host.nvidia[i][4] < 80
            for indices in host.monitored(plan.devices).values()
            for i in indices
        )
    )


def candidates(model, host, context, prior=(), *, hint=None):
    """Rebuild prior placements from the model and current budgets, never from saved args."""
    require(
        256 <= context <= 131072 and (not model.max_context or context <= model.max_context),
        "Contexto fuera del intervalo admitido por el modelo o el lanzador",
    )
    count = len(model.layers)
    kv = math.ceil(context * model.kv / MIB)
    full = math.ceil(model.weights / MIB)
    cache_ops = {"--cpu-moe", "--moe-cache-mib", "--moe-cache-host-mib", "--load-mode"}
    combos = []
    devs = sorted(host.devices, key=lambda d: -d.free)
    if (
        len(devs) > 1
        and {"--device", "--tensor-split", "--split-mode"} <= host.options
        and not host.shared
    ):
        combos.append([d for d in host.devices if d.free > GPU_MARGIN])
    if len(devs) == 1 or "--device" in host.options:
        combos.extend([d] for d in (devs if prior else devs[:2]))
    alternatives = []
    suggested = []

    def add(p):
        if fits(p, host) and p not in alternatives:
            alternatives.append(p)

    for group in combos:
        if not group:
            continue
        names = tuple(d.name for d in group)
        available = tuple(max(0, (d.free - GPU_MARGIN) // 512) for d in group)
        weights = available if len(group) > 1 else ()
        saved = [p for p in prior if p.get("devices") == list(names)]
        if not min(available):
            continue
        selected = []
        # For b13815 the output, if present, counts as the first offloaded layer.
        offloaded = model.output
        for ngl in range(1, count + 2):
            if ngl > 1:
                offloaded += model.layers[-(ngl - 1)]
            device_mib = math.ceil(offloaded / MIB + kv * (ngl - 1) / count)
            if device_mib == 0:
                continue
            need = tuple(math.ceil(device_mib * a / sum(available)) + GPU_MARGIN for a in available)
            ram = full + kv + RAM_MARGIN + 768 - (0 if host.shared else device_mib)
            commit = full + kv + 2048 if os.name == "nt" else ram
            p = Plan(ngl, names, weights, 0, 0, ram, need, commit)
            if fits(p, host):
                selected.append(p)
            for record in saved:
                if record.get("layers") != ngl or record.get("gpu_cache"):
                    continue
                split = record.get("proportions")
                if not weights:
                    add(p)
                elif (
                    isinstance(split, list)
                    and len(split) == len(group)
                    and all(
                        type(x) is int and 0 < x <= d.total // 512
                        for x, d in zip(split, group, strict=True)
                    )
                ):
                    budget = tuple(
                        math.ceil(device_mib * a / sum(split)) + GPU_MARGIN for a in split
                    )
                    add(Plan(ngl, names, tuple(split), 0, 0, ram, budget, commit))
        if selected:
            add(selected[-1])
            if hint == "cpu_offload":
                # Sample the middle of the actually feasible layer interval, not external bytes.
                middle = selected[len(selected) // 2]
                if middle.layers < count + 1:
                    add(middle)
                    suggested.append(middle)
        # Only enable direct expert I/O for the layouts this adapter can verify.
        if (
            len(group) == 1
            and model.arch == "gpt-oss"
            and model.experts
            and model.expert_bytes
            and cache_ops <= host.options
            and not host.shared
        ):
            static = math.ceil((model.weights - model.expert_bytes) / MIB) + kv
            max_cache = min(autocap(model), (group[0].free - static - GPU_MARGIN) // 1024 * 1024)

            def cache(gpu, ram, max_cache=max_cache, names=names, static=static):
                if (
                    type(gpu) is int
                    and type(ram) is int
                    and 1024 <= gpu <= max_cache
                    and 1024 <= ram <= 12288
                    and gpu % 1024 == ram % 1024 == 0
                ):
                    commit = gpu + ram + 10240 if os.name == "nt" else ram + 7168
                    add(
                        Plan(
                            count + 1,
                            names,
                            (),
                            gpu,
                            ram,
                            ram + 7168,
                            (gpu + static + GPU_MARGIN,),
                            commit,
                        )
                    )

            for record in saved:
                cache(record.get("gpu_cache"), record.get("ram_cache"))
            if max_cache >= 2048:
                for gpu, ram in (
                    (max_cache, 12288 if full > 32768 else 2048),
                    (max_cache - 1024, 6144 if full > 32768 else 1024),
                ):
                    if gpu < 1024:
                        continue
                    ram = min(ram, (host.ram.free - 7168) // 1024 * 1024)
                    if os.name == "nt":
                        ram = min(ram, (host.ram.commit - gpu - 10240) // 1024 * 1024)
                    cache(gpu, ram)
                    if hint == "moe_offload" and gpu == max_cache and ram >= 4096:
                        # Change host cache independently of GPU cache to measure its contribution.
                        before = len(alternatives)
                        cache(gpu, ram // 2048 * 1024)
                        if len(alternatives) > before:
                            suggested.append(alternatives[-1])
        if selected:
            add(selected[max(0, len(selected) - 1 - max(2, count // 8))])
    if sum(p not in suggested for p in alternatives) < 2 or prior or hint == "cpu_only":
        ram = full + kv + RAM_MARGIN + 768
        add(Plan(0, (), (), 0, 0, ram, (), ram))
    if hint == "gpu":
        # Prefer single-device full residency when feasible, then retain other native plans.
        alternatives.sort(
            key=lambda p: not (len(p.devices) == 1 and p.layers == count + 1 and not p.gpu_cache)
        )
    elif hint == "cpu_only":
        alternatives.sort(key=lambda p: bool(p.devices))
    elif hint == "tensor_parallel":
        # The local engine splits layers, not tensors; multi-device is just a candidate.
        alternatives.sort(key=lambda p: len(p.devices) < 2)
    elif hint in {"cpu_offload", "moe_offload"}:

        def rank(p):
            preferred = (
                bool(p.gpu_cache)
                if hint == "moe_offload"
                else (bool(p.devices) and not p.gpu_cache and p.layers < count + 1)
            )
            return (not preferred, p in suggested)

        alternatives.sort(key=rank)
        # Give the new distinct sample a chance within the default two-trial budget.
        if alternatives and suggested:
            candidate = next((p for p in suggested if p != alternatives[0]), None)
            if candidate is not None:
                alternatives.remove(candidate)
                alternatives.insert(1, candidate)
    return alternatives


def autocap(model):
    # Avoid allocating the entire bank again as a cache.
    return min(
        10240 if model.experts == 128 else 6144, int(model.expert_bytes / MIB * 0.8) // 1024 * 1024
    )

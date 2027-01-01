"""Build bounded candidates, then select only from measured, currently feasible plans."""

import math
import os
from dataclasses import asdict, dataclass, replace

from .models import MIB, require

GPU_MARGIN = 1152
RAM_MARGIN = 3072
# Tokens read at once. The first is the frugal default and the rest need spare GPU memory.
BATCHES = (128, 512, 1024, 2048)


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
    batch: int = BATCHES[0]

    @property
    def label(self):
        if not self.devices:
            return "CPU"
        device = "+".join(self.devices)
        if self.gpu_cache:
            return f"{device} · expertos {self.gpu_cache}/{self.ram_cache} MiB en GPU/RAM"
        return f"{device} · {self.layers} capas" + reading(self.batch)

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


def reading(batch):
    return "" if batch == BATCHES[0] else f" · lectura en bloques de {batch}"


def widen(plan, model, context, batch):
    """The same placement reading more tokens at once, or None when its cost is not known."""
    if (
        batch not in BATCHES[1:]
        or batch > context
        or not model.step
        or not plan.devices
        or plan.gpu_cache
        or plan.batch != BATCHES[0]
    ):
        return None
    extra = math.ceil((batch - plan.batch) * (model.step + 8 * context) / MIB)
    return replace(
        plan,
        batch=batch,
        gpu_need=tuple(n + extra for n in plan.gpu_need),
        ram_need=plan.ram_need + extra,
        commit_need=plan.commit_need + extra,
    )


def fits(plan, host):
    free = {d.name: d.free for d in host.devices}
    return (
        plan.ram_need <= host.ram.free
        and plan.commit_need <= host.ram.commit
        and all(n <= free.get(name, 0) for name, n in zip(plan.devices, plan.gpu_need, strict=True))
        and all(
            host.nvidia[i][4] < 80 for indices in host.monitored(plan.devices).values() for i in indices
        )
    )


def candidates(model, host, context, prior=()):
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
        offloaded = model.output + model.tied
        for ngl in range(1, count + 2):
            if ngl > 1:
                offloaded += model.layers[-(ngl - 1)]
            device_mib = math.ceil(offloaded / MIB + kv * (ngl - 1) / count)
            if device_mib == 0:
                continue
            need = tuple(math.ceil(device_mib * a / sum(available)) + GPU_MARGIN for a in available)
            tied = math.ceil(model.tied / MIB)
            ram = full + tied + kv + RAM_MARGIN + 768 - (0 if host.shared else device_mib)
            commit = full + tied + kv + 2048 if os.name == "nt" else ram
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
                    budget = tuple(math.ceil(device_mib * a / sum(split)) + GPU_MARGIN for a in split)
                    add(Plan(ngl, names, tuple(split), 0, 0, ram, budget, commit))
        if selected:
            add(selected[-1])
        # Only enable direct expert I/O for the layouts this adapter can verify.
        if (
            len(group) == 1
            and cacheable(model)
            and cache_ops <= host.options
            and not host.shared
        ):
            static = math.ceil((model.weights + model.tied - model.expert_bytes) / MIB) + kv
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
                for gpu, ram in cache_sizes(model, max_cache, full):
                    if gpu < 1024:
                        continue
                    ram = min(ram, (host.ram.free - 7168) // 1024 * 1024)
                    if os.name == "nt":
                        ram = min(ram, (host.ram.commit - gpu - 10240) // 1024 * 1024)
                    cache(gpu, ram)
        if selected:
            add(selected[max(0, len(selected) - 1 - max(2, count // 8))])
    if len(alternatives) < 2 or prior:
        ram = full + kv + RAM_MARGIN + 768
        add(Plan(0, (), (), 0, 0, ram, (), ram))
    for record in prior:
        for p in list(alternatives):
            wide = widen(p, model, context, record.get("batch"))
            if wide and wide.record() == record:
                add(wide)
    return alternatives


def cacheable(model):
    """Architectures whose expert cache has been exercised. The engine itself accepts any MoE."""
    known = model.arch == "gpt-oss" or model.arch.startswith("qwen")
    return bool(known and model.experts and model.active and model.expert_bytes)


def autocap(model):
    # Avoid allocating the entire bank again as a cache.
    most = int(model.expert_bytes / MIB * 0.8) // 1024 * 1024
    if model.arch == "gpt-oss":
        return min(10240 if model.experts == 128 else 6144, most)
    return most


def cache_sizes(model, largest, full):
    """GPU and RAM caches to try, in MiB. GPT-OSS keeps the sizes measured in E0.19."""
    if model.arch == "gpt-oss":
        ram = (12288, 6144) if full > 32768 else (2048, 1024)
    else:
        # Let the RAM hold what the GPU cannot, so the disk is only read for the rest.
        rest = math.ceil((model.expert_bytes / MIB - largest) / 1024) * 1024
        ram = min(12288, max(2048, rest))
        ram = (ram, max(1024, ram // 2048 * 1024))
    return (largest, ram[0]), (largest - 1024, ram[1])

"""Inspect the actual llama.cpp devices. Keep free memory out of the cache key."""

import csv
import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .models import MIB, PILOT, paths, require


@dataclass(frozen=True)
class Device:
    name: str
    description: str
    total: int
    free: int


@dataclass(frozen=True)
class Memory:
    total: int
    free: int
    commit: int


@dataclass
class Host:
    cpu: str
    cores: int
    ram: Memory
    devices: list
    nvidia: list
    shared: bool
    options: set
    version: str
    engine_id: str

    def identity(self):
        return dict(
            platform=platform.platform(),
            cpu=self.cpu,
            cores=self.cores,
            ram=self.ram.total,
            accelerators=[[d.name, d.description, d.total] for d in self.devices],
            drivers=[x[:3] for x in self.nvidia],
            shared=self.shared,
            engine=self.version,
            libraries=self.engine_id,
        )

    def monitored(self, names):
        """Match selected devices to nvidia-smi, including mixed-vendor machines."""
        mapping = {}
        visible = any(os.getenv(v) for v in ("CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"))
        same = not visible and [d.description for d in self.devices] == [g[0] for g in self.nvidia]
        for i, d in enumerate(self.devices):
            if d.name not in names:
                continue
            indices = [i] if same else [j for j, g in enumerate(self.nvidia) if d.description == g[0]]
            if not indices and "nvidia" in d.description.lower():
                indices = list(range(len(self.nvidia)))
            if indices:
                mapping[d.name] = tuple(indices)
        return mapping


def samples(host, mapping, cards):
    """Keep PCI identities stable even if enumeration order changes during a run."""
    by_id = {g[1]: g for g in cards}
    seen = {}
    for indices in mapping.values():
        for i in indices:
            g = by_id.get(host.nvidia[i][1])
            require(
                g and g[:3] == host.nvidia[i][:3], "No se pudo verificar el estado de la GPU elegida"
            )
            seen[i] = g
    return seen


def memory():
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (k, ctypes.c_uint64)
                for k in ("total", "free", "limit", "commit", "vtotal", "vfree", "reserved")
            ]

        s = Status()
        s.length = ctypes.sizeof(s)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise ctypes.WinError()
        return Memory(s.total // MIB, s.free // MIB, s.commit // MIB)
    if sys.platform == "darwin":
        total = int(output(["sysctl", "-n", "hw.memsize"])) // MIB
        vm = output(["vm_stat"])
        page = int(re.search(r"page size of (\d+)", vm)[1])
        free = sum(int(n) for n in re.findall(r"Pages (?:free|inactive):\s+(\d+)", vm)) * page // MIB
        return Memory(total, free, free)
    if sys.platform.startswith("linux"):
        mem = dict(re.findall(r"^(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M))
        total, free = int(mem["MemTotal"]) // 1024, int(mem["MemAvailable"]) // 1024
        try:
            root = Path("/sys/fs/cgroup")
            limit = int((root / "memory.max").read_text())
            used = int((root / "memory.current").read_text())
            total, free = min(total, limit // MIB), min(free, max(limit - used, 0) // MIB)
        except (OSError, ValueError):
            pass
        return Memory(total, free, free)
    raise ValueError("Sistema sin lector de memoria disponible")


def locate():
    custom = os.getenv("PLANLOCK_SERVER")
    if custom:
        path = Path(custom).expanduser().resolve()
        require(path.is_file(), "PLANLOCK_SERVER no apunta a un ejecutable")
        return path
    for p in (PILOT / "engine/llama-server.exe", paths()[0] / "engine/llama-server.exe"):
        if os.name == "nt" and p.is_file():
            return p.resolve()
    program = shutil.which("llama-server")
    if program:
        return Path(program).resolve()
    raise FileNotFoundError(
        "Falta llama-server. Usa planlock --setup en Windows x64 o especifica PLANLOCK_SERVER."
    )


def output(cmd, env=None):
    return subprocess.check_output(
        cmd,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        stderr=subprocess.STDOUT,
        timeout=18,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def server_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_RPC"))}


def graphics():
    """Device name, PCI location, driver, remaining MiB, temperature."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,pci.bus_id,driver_version,memory.free,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        data = output(cmd)
        return [
            [n, p, d, int(f), int(t) if t.isdecimal() else 0]
            for n, p, d, f, t in csv.reader(data.splitlines(), skipinitialspace=True)
        ]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def devices(text):
    rows = re.findall(r"^\s*([\w.-]+): (.*?) \((\d+) MiB, (\d+) MiB free\)", text, re.M)
    return [
        Device(n, desc, int(total), min(int(total), int(free)))
        for n, desc, total, free in rows
        if n != "CPU"
    ]


def lib_id(exe):
    h = hashlib.sha256()
    files = {exe}
    for pattern in ("*llama*.dll", "*ggml*.dll", "libllama.so*", "libggml*.so*", "lib*.dylib"):
        files.update(exe.parent.glob(pattern))
    for f in sorted(files):
        if f.is_file():
            h.update(f.name.encode())
            with f.open("rb") as stream:
                for block in iter(lambda: stream.read(2**20), b""):
                    h.update(block)
    return h.hexdigest()


def probe(exe):
    env = server_env()
    version = output([exe, "--version"], env).strip().splitlines()
    help_text = output([exe, "--help"], env)
    opts = set(re.findall(r"--[\w-]+", help_text))
    require(
        {"--api-key", "--no-webui", "--offline", "--gpu-layers"} <= opts
        and "LLAMA_API_KEY" in help_text,
        "El motor no admite los controles locales requeridos. Usa llama-server b13815 o compatible.",
    )
    listing = output([exe, "--list-devices"], env)
    devs = devices(listing)
    require(devs or "Available devices" in listing, "Respuesta de --list-devices desconocida")
    cards = graphics()
    if [x[0] for x in cards] == [d.description for d in devs]:
        devs = [
            Device(d.name, d.description, d.total, min(d.free, x[3]))
            for d, x in zip(devs, cards, strict=True)
        ]
    shared = any(
        re.search(
            r"Apple|Metal|GB10|Tegra|Jetson|Intel.*(?:Iris|UHD)", d.name + " " + d.description, re.I
        )
        for d in devs
    )
    cpu = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return Host(
        cpu,
        cores,
        memory(),
        devs,
        cards,
        shared,
        opts,
        next((v for v in version if v.startswith("version:")), version[-1]),
        lib_id(exe),
    )

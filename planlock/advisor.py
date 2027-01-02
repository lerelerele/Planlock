"""Optional llmfit adapter. Advice never bypasses Planlock's measured placement checks."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import hardware
from .models import PILOT, PILOT_MODELS, catalog, paths, require

TESTED_VERSION = "1.1.28"
COMMANDS = {"recommend", "compare", "upgrade", "doctor", "cluster"}
USE_CASES = ("general", "coding", "reasoning", "chat", "multimodal", "embedding")
RUNTIMES = ("llamacpp", "mlx", "vllm", "bitnetcpp", "any")


def executable():
    explicit = os.environ.get("PLANLOCK_LLMFIT")
    if explicit:
        exe = Path(explicit).expanduser().resolve()
        require(exe.is_file(), "PLANLOCK_LLMFIT no apunta a un ejecutable")
        return str(exe)
    name = "llmfit.exe" if os.name == "nt" else "llmfit"
    local = paths()[0] / f"llmfit-{TESTED_VERSION}" / "bin" / name
    if local.is_file():
        return str(local)
    found = shutil.which("llmfit")
    if found:
        return found
    raise FileNotFoundError(
        f"Falta llmfit. Instala llmfit=={TESTED_VERSION} o define PLANLOCK_LLMFIT. "
        "La ejecución de modelos de Planlock sigue disponible."
    )


def call(exe, args, *, timeout=120):
    # No shell, no model downloads, no benchmarking or sharing via llmfit.
    result = subprocess.run(
        [exe, *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"llmfit terminó con código {result.returncode}: {message[:1000]}")
    return result.stdout


def document(exe, args, *, models=False, timeout=120):
    raw = call(exe, args, timeout=timeout)

    def reject_constant(value):
        raise ValueError(f"Número no válido en JSON de llmfit: {value}")

    data = json.loads(raw, parse_constant=reject_constant)
    require(
        isinstance(data, dict) and isinstance(data.get("system"), dict),
        "Respuesta de llmfit incompatible: falta system",
    )
    gpus = data["system"].get("gpus", [])
    require(
        isinstance(gpus, list)
        and all(
            isinstance(g, dict)
            and isinstance(g.get("pcie_links", []), list)
            and all(isinstance(link, dict) for link in g.get("pcie_links", []))
            for g in gpus
        ),
        "Respuesta de llmfit incompatible: formato de GPU",
    )
    if models:
        require(
            isinstance(data.get("models"), list)
            and all(isinstance(m, dict) and isinstance(m.get("name"), str) for m in data["models"]),
            "Respuesta de llmfit incompatible: falta models",
        )
    return data


def version(exe):
    return call(exe, ["--version"]).strip()


# Only well-known GGUF file types. Unknown/mixed formats do not guide the planner.
PLACEMENT_QUANTS = {0: "F32", 1: "F16", 7: "Q8_0", 15: "Q4_K_M", 38: "MXFP4"}
PLACEMENT_MODES = {"gpu", "cpu_only", "cpu_offload", "moe_offload", "tensor_parallel"}


def placement_advice(model, context, catalog_id=None, enabled=True):
    """Ask about a known local artifact, never execute a provider command or trust its budgets."""
    result = {"source": "llmfit", "status": "not_mapped", "verified_by_planlock": False}
    if not enabled:
        return dict(result, status="disabled")
    if catalog_id is None:
        for alias, relative in PILOT_MODELS.items():
            expected = 32 if alias == "gpt-oss:20b" else 128
            if (
                model.path.resolve() == (PILOT / relative).resolve()
                and model.arch == "gpt-oss"
                and model.experts == expected
            ):
                catalog_id = "openai/" + alias.replace(":", "-")
                break
    if not catalog_id:
        return result
    result["catalog_id"] = catalog_id
    try:
        exe = executable()
        result["version"] = call(exe, ["--version"], timeout=5).strip()
        data = document(
            exe,
            [
                "--max-context",
                str(context),
                "recommend",
                "--json",
                "--codes",
                "--runtime",
                "llamacpp",
                "--models=" + catalog_id,
            ],
            models=True,
            timeout=20,
        )
        rows = [r for r in data["models"] if r["name"] == catalog_id]
        if len(rows) != 1:
            return dict(result, status="no_exact_match")
        row = rows[0]
        expected = PLACEMENT_QUANTS.get(model.file_type)
        result.update(
            local_quant=expected,
            recommended_quant=row.get("best_quant"),
            runnable=row.get("runnable"),
            run_mode=row.get("run_mode"),
        )
        if (
            row.get("runtime") != "llamacpp"
            or row.get("format") != "gguf"
            or row.get("effective_context_length") != context
        ):
            return dict(result, status="incompatible_estimate")
        if row.get("runnable") is not True:
            return dict(result, status="not_runnable_in_llmfit")
        if not expected or row.get("best_quant") != expected:
            return dict(result, status="quant_mismatch")
        if not isinstance(row.get("run_mode"), str) or row["run_mode"] not in PLACEMENT_MODES:
            return dict(result, status="unknown_mode")
        return dict(result, status="guided")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return dict(result, status="unavailable", error=str(exc)[:500])


def recommendations(exe, args, names=(), overrides=()):
    command = [*overrides, "--max-context", str(args.context), "recommend", "--json", "--codes"]
    if args.runtime != "any":
        command += ["--runtime", args.runtime]
    if names:
        # A single argument, explicitly namespaced by the flag. Never execute commands in output.
        command += ["--models=" + ",".join(names)]
    else:
        command += ["--limit", str(args.limit)]
    if args.use_case:
        command += ["--use-case", args.use_case]
    data = document(exe, command, models=True)
    installed = catalog()
    for row in data["models"]:
        tag = row.get("ollama_name")
        exact = tag if isinstance(tag, str) else None
        if exact and exact not in installed and ":" not in exact:
            exact += ":latest"
        row["planlock_local_alias"] = exact if exact in installed else None
        # Preserve provider estimates and source labels but never treat these as verified placements.
    return data


def show_system(system):
    print(f"CPU · {system.get('cpu_name', '?')} · {system.get('cpu_cores', '?')} hilos")
    print(f"RAM · {system.get('available_ram_gb', '?')}/{system.get('total_ram_gb', '?')} GiB")
    for gpu in system.get("gpus", []):
        print(
            f"  {gpu.get('count', 1)} × {gpu.get('name', '?')} · "
            f"{gpu.get('vram_gb', '?')} GiB por GPU · {gpu.get('backend', '?')}"
        )
        print(
            f"    VRAM libre del grupo: {gpu.get('free_vram_gb')} GiB · "
            f"ancho de banda de catálogo: {gpu.get('memory_bandwidth_gbps')} GB/s"
        )
        for link in gpu.get("pcie_links", []):
            print(f"    PCIe {link.get('generation')} x{link.get('width')}")
    if system.get("unified_memory"):
        print("Memoria unificada: GPU y CPU comparten el mismo presupuesto.")


def show_models(data):
    show_system(data["system"])
    print(f"\n{'Modelo':<46} {'Quant':<12} {'Modo':<12} {'tok/s':>8} {'Origen':<21}")
    for row in data["models"]:
        name = row["name"]
        quant = row.get("best_quant") or row.get("quantization") or "?"
        speed = row.get("estimated_tps")
        estimate = (
            f"{speed:.1f}"
            if row.get("runnable") is not False and isinstance(speed, (int, float)) and speed > 0
            else "—"
        )
        origin = row.get("estimate_confidence", "unknown")
        print(
            f"{name:<46} {str(quant):<12} {str(row.get('run_mode', '?')):<12} {estimate:>8} {origin}"
        )
        print(
            f"  Ajuste: {row.get('fit_level', '?')} · motor: {row.get('runtime', '?')} · "
            f"formato: {row.get('format', '?')} · memoria: {row.get('memory_required_gb', '?')} GiB"
        )
        if row.get("runnable") is False:
            print(
                "  llmfit no lo considera ejecutable; Planlock puede evaluar sus propios repartos."
            )
        if row.get("planlock_local_alias"):
            print(f"  Archivo local localizado: {row['planlock_local_alias']}")
    if not data["models"]:
        print("Sin recomendaciones con los recursos y filtros indicados.")
    print(
        "Predicciones o mediciones externas de llmfit. Planlock debe verificar los pesos y medir el reparto."
    )


def doctor():
    result = {
        "platform": platform.platform(),
        "ram_mib": vars(hardware.memory()),
        "nvidia": hardware.graphics(),
        "local_models": len(catalog()),
    }
    try:
        result["engine"] = str(hardware.locate())
    except (OSError, ValueError):
        result["engine"] = None
    try:
        exe = executable()
        result["llmfit"] = {"version": version(exe), **document(exe, ["system", "--json"])}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["llmfit"] = {"error": str(exc)}
    return result


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Debe ser mayor que cero")
    return n


def parse(argv):
    p = argparse.ArgumentParser(prog=f"planlock {argv[0]}")
    p.add_argument("--json", action="store_true", help="Salida estructurada")
    if argv[0] == "cluster":
        p.add_argument("family", help="Familia de modelos del catálogo llmfit")
        p.add_argument("--context", type=positive_int, default=8192)
        p.add_argument("--users", type=positive_int)
        p.add_argument("--precision", choices=("16bit", "8bit", "4bit"))
    elif argv[0] != "doctor":
        p.add_argument("--context", type=positive_int, default=2048)
        p.add_argument("--limit", type=positive_int, default=10)
        p.add_argument("--runtime", choices=RUNTIMES, default="llamacpp")
        use = p.add_mutually_exclusive_group()
        use.add_argument("--use-case", choices=USE_CASES)
        use.add_argument("--coding", dest="use_case", action="store_const", const="coding")
        if argv[0] == "compare":
            p.add_argument("models", nargs="+", help="Identificadores exactos del catálogo llmfit")
        else:
            p.add_argument(
                "--models", nargs="+", default=[], help="Identificadores del catálogo llmfit"
            )
        if argv[0] == "upgrade":
            p.add_argument("--ram", type=positive_int, metavar="GiB")
            p.add_argument("--vram", type=positive_int, metavar="GiB")
            p.add_argument("--cores", type=positive_int)
            p.add_argument("--profile", help="Perfil de hardware llmfit (nombre o ruta)")
    args = p.parse_args(argv[1:])
    if argv[0] not in {"doctor", "cluster"}:
        if any(not m.strip() or "," in m for m in args.models):
            p.error("Cada identificador debe darse por separado, sin comas")
        if argv[0] == "compare" and len(set(args.models)) < 2:
            p.error("Indica al menos dos modelos distintos")
        if argv[0] == "upgrade":
            if not any((args.ram, args.vram, args.cores, args.profile)):
                p.error("Indica --ram, --vram, --cores o --profile")
            if args.profile and any((args.ram, args.vram, args.cores)):
                p.error("--profile describe un equipo completo; no se combina con otros cambios")
    return args


def main(argv):
    action = argv[0]
    args = parse(argv)
    try:
        if action == "doctor":
            result = doctor()
            if not args.json:
                print(
                    f"Planlock · {result['platform']} · RAM {result['ram_mib']['free'] / 1024:.2f} GiB libre"
                )
                print(
                    f"Motor · {result['engine'] or 'no localizado'} · modelos locales {result['local_models']}"
                )
                ext = result["llmfit"]
                if "error" in ext:
                    print(f"Diagnóstico llmfit no disponible · {ext['error']}")
                else:
                    print(ext["version"])
                    show_system(ext["system"])
        elif action == "cluster":
            exe = executable()
            command = ["cluster", "plan", "--context", str(args.context), "--json"]
            if args.users:
                command += ["--users", str(args.users)]
            if args.precision:
                command += ["--precision", args.precision]
            command += ["--", args.family]
            data = json.loads(call(exe, command))
            require(isinstance(data, (dict, list)), "Respuesta JSON de clúster incompatible")
            result = {
                "source": "llmfit",
                "version": version(exe),
                "verified_by_planlock": False,
                "mode": "read_only_cluster_plan",
                "plan": data,
            }
            if not args.json:
                print(
                    "Planificación estimada de un clúster configurado en llmfit. No inicia ni modifica nodos."
                )
                print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            exe = executable()
            result = {"source": "llmfit", "version": version(exe), "verified_by_planlock": False}
            actual = recommendations(exe, args, args.models)
            if action == "upgrade":
                overrides = []
                if args.profile:
                    overrides = ["--profile=" + args.profile]
                else:
                    for flag, value in (
                        ("--ram", args.ram),
                        ("--memory", args.vram),
                        ("--cpu-cores", args.cores),
                    ):
                        if value is not None:
                            overrides += [
                                flag + "=" + str(value) + ("" if flag == "--cpu-cores" else "G")
                            ]
                result.update(
                    current=actual,
                    simulated=recommendations(exe, args, args.models, overrides),
                    simulation_overrides=overrides,
                    note="Simulación de capacidad o perfil; no es una medición de rendimiento",
                )
                if not args.json:
                    print("Equipo actual")
                    show_models(result["current"])
                    print("\nEquipo simulado · no es una medición")
                    show_models(result["simulated"])
            else:
                result.update(system=actual["system"], models=actual["models"])
                if not args.json:
                    print(result["version"])
                    show_models(result)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Planlock · {exc}", file=sys.stderr)
        return 1

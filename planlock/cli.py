"""One local command from model lookup to a measured interactive session."""

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time

from . import __version__, advisor
from .compat import adapt
from .engine import serve
from .hardware import locate, probe
from .models import catalog, inspect, require, resolve
from .planner import candidates
from .provision import pull, setup
from .tuning import calibrate, enough, fingerprint, reserve


def parser():
    p = argparse.ArgumentParser(
        prog="planlock",
        description="Busca, mide y ejecuta un modelo GGUF de texto local.",
        epilog="Asesor opcional llmfit: recommend, compare, upgrade, doctor, cluster (cada uno tiene --help).",
    )
    p.add_argument(
        "model", nargs="?", metavar="MODELO", help="Nombre local, etiqueta de Ollama o ruta GGUF"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Enumerar modelos locales sin cargarlos")
    mode.add_argument(
        "--setup",
        action="store_true",
        help="Instalar el motor verificado para Windows x64 si falta",
    )
    mode.add_argument(
        "--plan", action="store_true", help="Solo estimar repartos, sin cargar los pesos"
    )
    mode.add_argument("--bench", action="store_true", help="Mostrar el benchmark y salir")
    mode.add_argument("--ask", metavar="TEXTO", help="Ejecutar una consulta y salir")
    mode.add_argument("--run", action="store_true", help="Abrir el chat sin pedir confirmación")
    p.add_argument(
        "--pull",
        action="store_true",
        help="Permitir descargar la etiqueta ausente a través de Ollama local",
    )
    p.add_argument(
        "--refresh", action="store_true", help="Repetir la medición sin usar el perfil guardado"
    )
    p.add_argument("--context", type=int, default=2048, help="Contexto en tokens (2048)")
    p.add_argument(
        "--rounds",
        type=int,
        default=2,
        choices=range(1, 11),
        help="Repeticiones por reparto tras calentar",
    )
    p.add_argument(
        "--tokens", type=int, default=16, choices=(8, 16, 24, 32, 64), help="Tokens por prueba"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=2,
        choices=range(1, 7),
        help="Máximo de repartos válidos a medir",
    )
    p.add_argument(
        "--metric",
        choices=("balanced", "generation"),
        default="balanced",
        help="Menor tiempo total con el modelo cargado o mayor velocidad de generación",
    )
    p.add_argument("--json", action="store_true", help="Salida para automatización, sin chat")
    guidance = p.add_mutually_exclusive_group()
    guidance.add_argument(
        "--no-advisor", action="store_true", help="No consultar llmfit para nuevos repartos"
    )
    guidance.add_argument(
        "--advisor-model", metavar="ID", help="Vincular el GGUF local a un ID exacto de llmfit"
    )
    p.add_argument("--version", action="version", version=__version__)
    return p


def confirm(message):
    try:
        return input(message + " [s/N] ").strip().lower() in {"s", "sí", "si", "y", "yes"}
    except EOFError:
        return False


def inventory(as_json):
    models = catalog()
    sizes = {k: round(p.stat().st_size / 2**30, 2) for k, p in models.items()}
    if as_json:
        print(json.dumps({"local_gib": sizes}, ensure_ascii=False))
        return
    print("Modelos locales · tamaño en disco · compatibilidad pendiente de verificar")
    for name, gib in sizes.items():
        print(f"  {name:<40} {gib:>7.2f} GiB")
    print("\nUso · planlock <modelo>  o  planlock <archivo.gguf>")


def describe(host, model):
    return dict(
        architecture=model.arch,
        file_type=model.file_type,
        file_bytes=model.size,
        blocks=len(model.layers),
        experts=model.experts,
        active_experts=model.active,
        ram_free_mib=host.ram.free,
        shared_memory=host.shared,
        cpu=host.cpu,
        devices=[vars(d) for d in host.devices],
        engine=host.version,
    )


def render(result):
    print("\nBenchmark · continuación numérica · mediana tras calentamiento")
    print(
        "Medición guardada" if result["cached"] else "Medición nueva",
        time.strftime("%Y-%m-%d %H:%M", time.localtime(result["measured_at"])),
    )
    p = result["protocol"]
    print(f"Contexto {p['context']} · {p['rounds']} pruebas de {p['tokens']} tokens por reparto")
    print(
        f"{'Reparto':<57} {'Carga':>8} {'1er token':>10} {'Entrada':>10} {'Generación':>12} {'Total':>10}"
    )
    for trial in result["results"]:
        plan, med = trial["plan"], trial["median"]
        label = "+".join(plan["devices"]) or "CPU"
        if plan["gpu_cache"]:
            label += f" · caché GPU/RAM {plan['gpu_cache']}/{plan['ram_cache']} MiB"
        elif plan["layers"]:
            label += f" · {plan['layers']} capas"
        mark = "*" if plan == result["selected"] else " "
        print(
            f"{mark} {label:<55} {trial['load_s']:>7.1f}s {med['first_ms']:>8.0f}ms "
            f"{med['prompt_tps']:>10.1f} {med['decode_tps']:>12.2f} {med['wall_ms']:>8.0f}ms"
        )
    print("Entrada y generación en tokens/s · el total excluye la carga.")
    obs = result["observed"]
    print("Elegido ·", result["label"])
    print(
        "Búferes de pesos ·",
        " · ".join(f"{d} {v / 1024:.2f} GiB" for d, v in obs["weights_mib"].items()),
    )
    if "CPU_Mapped" in obs["weights_mib"]:
        print(
            "CPU_Mapped indica el tamaño del archivo mapeado. La RAM ocupada puede ser mucho menor."
        )
    if obs.get("direct_io"):
        print(
            f"Caché de expertos · GPU {obs['gpu_cache_mib'] / 1024:.2f} GiB · RAM "
            f"{obs['ram_cache_mib'] / 1024:.2f} GiB · lectura directa de disco"
        )
    if len(result["results"]) == 1:
        print("Un solo reparto válido. No se ha demostrado ventaja sobre otra configuración.")
    if result["discarded"]:
        print(f"Descartados · {len(result['discarded'])}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in advisor.COMMANDS:
        return advisor.main(argv)
    p = parser()
    args = p.parse_args(argv)
    if args.json and (args.run or args.ask is not None):
        p.error("--json no abre el chat")
    if args.pull and (args.plan or args.list or args.setup or not args.model):
        p.error("--pull requiere un modelo y no se admite en la vista previa")
    if args.ask is not None and not args.ask.strip():
        p.error("Escribe una pregunta")
    if args.advisor_model and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", args.advisor_model
    ):
        p.error("--advisor-model requiere un ID exacto proveedor/modelo")
    interactive = sys.stdin.isatty() and not args.json

    def log(msg):
        if not args.json:
            print(msg, flush=True)

    lock = None
    try:
        if not (args.list or args.plan) and (args.model or args.setup):
            lock = reserve()
        if args.setup:
            exe = setup()
            print(json.dumps({"engine": str(exe)}) if args.json else f"Motor disponible · {exe}")
            return 0
        if args.list or not args.model:
            inventory(args.json)
            return 0
        try:
            path = resolve(args.model)
        except LookupError:
            if not args.pull:
                raise
            pull(args.model)
            path = resolve(args.model)
        model = inspect(path)
        try:
            exe = locate()
        except FileNotFoundError:
            if not (
                os.name == "nt"
                and interactive
                and not args.plan
                and confirm("Falta el motor. ¿Descargar llama.cpp para Windows x64 (31 MB)?")
            ):
                raise
            exe = setup()
        host = probe(exe)
        overview = describe(host, model)
        log(
            f"{args.model} · {model.arch} · {model.size / 2**30:.2f} GiB · {len(model.layers)} bloques"
        )
        if model.experts:
            log(f"{model.experts} expertos por capa MoE · {model.active} activos")
        log(f"RAM libre {host.ram.free / 1024:.2f} GiB · CPU {host.cores} hilos")
        for dev in host.devices:
            log(f"{dev.name} · {dev.description} · {dev.free / 1024:.2f} GiB libres")

        def advise():
            return advisor.placement_advice(
                model, args.context, args.advisor_model, not args.no_advisor
            )

        if args.plan:
            advice = advise()
            hint = advice.get("run_mode") if advice["status"] == "guided" else None
            plans = candidates(model, host, args.context, hint=hint)
            overview["needs_header_copy"] = bool(
                model.rope_offset and "build 13815," in host.version
            )
            if args.json:
                print(
                    json.dumps(
                        dict(
                            system=overview,
                            candidates=[p.record() for p in plans],
                            placement_advice=advice,
                        ),
                        ensure_ascii=False,
                    )
                )
            else:
                log("Estimaciones con margen, pendientes de medición")
                log(f"Asesor de reparto: {advice['status']}" + (f" ({hint})" if hint else ""))
                if overview["needs_header_copy"]:
                    log(
                        f"El motor necesitará una copia local de {model.size / 2**30:.2f} GiB para la cabecera."
                    )
                for plan in plans:
                    log(
                        f"  {plan.label} · RAM {plan.ram_need / 1024:.2f} GiB · GPU {sum(plan.gpu_need) / 1024:.2f} GiB"
                    )
                if not plans:
                    log("No hay ningún reparto con margen suficiente.")
            return 0 if plans else 2
        model = adapt(model, host, log)
        options = dict(
            metric=args.metric,
            context=args.context,
            rounds=args.rounds,
            tokens=args.tokens,
            limit=args.limit,
        )
        plan, row, data, cached = calibrate(
            exe, host, model, options, log, args.refresh, advice_factory=advise
        )
        result = dict(
            data,
            system=overview,
            cached=cached,
            selected=plan.record(),
            label=plan.label,
            observed=row["placement"],
        )
        result["measured_at"] = row.get("measured_at", data["measured_at"])
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0
        render(result)
        if args.bench or not (
            args.ask or args.run or (interactive and confirm("¿Ejecutar el modelo?"))
        ):
            return 0
        # The user can wait arbitrarily long at the prompt.
        current = probe(exe)
        require(
            fingerprint(current, model, options) == data["key"] and enough(plan, current, row),
            "El equipo, el modelo o la memoria disponible han cambiado. Repite el comando.",
        )
        log("Cargando la configuración seleccionada…")
        with serve(exe, model, current, plan, args.context) as session:
            if args.ask:
                session.chat(args.ask)
            else:
                log("Consultas independientes, sin historial. Pulsa Intro para salir.")
                while True:
                    try:
                        message = input("\nPregunta > ").strip()
                    except EOFError:
                        break
                    if not message:
                        break
                    session.chat(message)
        return 0
    except KeyboardInterrupt:
        print("\nInterrumpido.", file=sys.stderr)
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        LookupError,
        subprocess.SubprocessError,
        http.client.HTTPException,
    ) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Planlock · {exc}", file=sys.stderr)
        return 1
    finally:
        if lock is not None:
            lock.close()

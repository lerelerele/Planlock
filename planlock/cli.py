"""One local command from model lookup to a measured interactive session."""

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time

from . import __version__, choice, compare, external
from .compat import adapt
from .engine import Conversation, Unanswered, serve
from .hardware import locate, probe
from .integrity import check_precision, precision, verify
from .models import catalog, inspect, require, resolve
from .planner import BATCHES, candidates, reading
from .provision import pull, setup
from .tuning import calibrate, differences, enough, fingerprint, reserve, score
from .workloads import PROFILES


def parser():
    p = argparse.ArgumentParser(
        prog="planlock", description="Busca, mide y ejecuta un modelo GGUF de texto local."
    )
    p.add_argument(
        "model", nargs="?", metavar="MODELO", help="Nombre local, etiqueta de Ollama o ruta GGUF"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Enumerar modelos locales sin cargarlos")
    mode.add_argument(
        "--setup", action="store_true", help="Instalar el motor verificado para Windows x64 si falta"
    )
    mode.add_argument("--plan", action="store_true", help="Solo estimar repartos, sin cargar los pesos")
    mode.add_argument("--bench", action="store_true", help="Mostrar el benchmark y salir")
    mode.add_argument(
        "--verify", action="store_true", help="Volver a leer todos los pesos, comprobar su huella y salir"
    )
    mode.add_argument("--ask", metavar="TEXTO", help="Ejecutar una consulta y salir")
    mode.add_argument("--run", action="store_true", help="Abrir el chat sin pedir confirmación")
    mode.add_argument(
        "--measure",
        metavar="MOTOR[=URL]",
        help="Medir un motor ya arrancado en este equipo. Sin URL, Planlock arranca y detiene llama.cpp, polystrata, strata, basalt, "
        "seppia, maya, magnitude, capy, ninfer o adamant",
    )
    mode.add_argument("--compare", action="store_true", help="Comparar los motores medidos")
    p.add_argument("--served", metavar="ID", help="Modelo a medir si el motor ofrece varios")
    p.add_argument("--note", metavar="TEXTO", help="Condición que guardar con la medición")
    p.add_argument(
        "--pull",
        action="store_true",
        help="Permitir descargar la etiqueta ausente a través de Ollama local",
    )
    p.add_argument(
        "--refresh", action="store_true", help="Repetir la medición sin usar el perfil guardado"
    )
    p.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="auto",
        help="Uso principal. auto equilibra chat, código y documentos",
    )
    p.add_argument("--sha256", metavar="HUELLA", help="Huella SHA-256 que deben tener los pesos")
    p.add_argument(
        "--accept-precision",
        action="store_true",
        help="Continuar aunque los pesos no tengan la precisión que indica el nombre",
    )
    p.add_argument("--context", type=int, help="Contexto en tokens (8192, o el máximo del modelo si es menor)")
    p.add_argument(
        "--rounds",
        type=int,
        choices=range(1, 11),
        help="Repeticiones de cada uso (2 por reparto, 3 al medir un motor)",
    )
    p.add_argument(
        "--tokens",
        type=int,
        choices=(8, 16, 24, 32, 64, 128),
        help="Tokens generados por prueba (48 en chat y código, 24 en documentos)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=2,
        choices=range(1, 7),
        help="Máximo de repartos válidos a medir (2). Con 2 o más se prueban después hasta tres tamaños de "
        "lectura, cada uno con su carga. Con 1 solo se mide un reparto",
    )
    p.add_argument(
        "--metric",
        choices=("balanced", "generation"),
        default="balanced",
        help="Menor tiempo total con el modelo cargado o mayor velocidad de generación",
    )
    p.add_argument(
        "--engine",
        choices=("auto", choice.OWN, *external.OPEN),
        default="auto",
        help="Motor con el que ejecutar el modelo. auto mide los instalados y elige",
    )
    p.add_argument(
        "--accept-compression",
        action="store_true",
        help="Permitir elegir motores que comprimen la memoria de la conversación",
    )
    p.add_argument("--json", action="store_true", help="Salida para automatización, sin chat")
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
        precision=precision(model),
        experts=model.experts,
        active_experts=model.active,
        ram_free_mib=host.ram.free,
        shared_memory=host.shared,
        cpu=host.cpu,
        devices=[vars(d) for d in host.devices],
        engine=host.version,
    )


def label(plan):
    name = "+".join(plan["devices"]) or "CPU"
    if plan["gpu_cache"]:
        return name + f" · caché GPU/RAM {plan['gpu_cache']}/{plan['ram_cache']} MiB"
    name += f" · {plan['layers']} capas" if plan["layers"] else ""
    return name + reading(plan.get("batch", BATCHES[0]))


def winners(results, metric):
    """Fastest measured placement for each kind of use, before checking the free memory."""
    names = list(results[0]["workloads"])
    if len(names) > 1:
        names.insert(0, "auto")
    return {n: min(results, key=lambda r: score(r, metric, n))["plan"] for n in names}


def show_integrity(report):
    source = {
        "publicada": "coincide con la publicada por Ollama",
        "indicada": "coincide con la indicada",
        "propia": "registrada en este equipo, sin referencia externa",
    }[report["reference"]]
    print(f"Pesos · SHA-256 {report['sha256'][:16]}… {source}")
    kinds = " · ".join(f"{name} {share:g} %" for name, share in list(report["precision"].items())[:4])
    print("Precisión del archivo, sin modificar ·", kinds)


def render(result):
    print("\nBenchmark · mediana con el modelo ya cargado")
    print(
        "Medición guardada" if result["cached"] else "Medición nueva",
        time.strftime("%Y-%m-%d %H:%M", time.localtime(result["measured_at"])),
    )
    p = result["protocol"]
    print(f"Contexto {p['context']} · {p['rounds']} pruebas de cada uso por reparto")
    for trial in result["results"]:
        mark = "*" if trial["plan"] == result["selected"] else " "
        print(f"\n{mark} {label(trial['plan'])} · carga {trial['load_s']:.1f} s")
        print(f"  {'Uso':<12} {'Tokens':>7} {'1er token':>11} {'Entrada':>9} {'Generación':>11} {'Total':>10}")
        for name, use in trial["workloads"].items():
            med = use["median"]
            size = max(r["prompt_tokens"] for r in use["rows"])
            print(
                f"  {name:<12} {size:>7} {med['first_ms']:>9.0f}ms {med['prompt_tps']:>9.1f} "
                f"{med['decode_tps']:>11.2f} {med['wall_ms']:>8.0f}ms"
            )
    print("\nEntrada y generación en tokens/s · el total excluye la carga.")
    if len(result["results"]) > 1:
        fastest = result["fastest"]
        if all(plan == next(iter(fastest.values())) for plan in fastest.values()):
            print("El mismo reparto es el más rápido en todos los usos medidos.")
        else:
            for name, plan in fastest.items():
                print(f"Más rápido en {name} · {label(plan)}")
        changed, total = result["different_answers"]
        if changed:
            print(
                f"Aviso · {changed} de {total} respuestas largas cambian según el reparto. "
                "El control numérico coincide."
            )
    print(f"Perfil · {result['profile']}")
    obs = result["observed"]
    print("Elegido ·", result["label"])
    print(
        "Búferes de pesos ·",
        " · ".join(f"{d} {v / 1024:.2f} GiB" for d, v in obs["weights_mib"].items()),
    )
    if "CPU_Mapped" in obs["weights_mib"]:
        print("CPU_Mapped indica el tamaño del archivo mapeado. La RAM ocupada puede ser mucho menor.")
    if obs.get("direct_io"):
        print(
            f"Caché de expertos · GPU {obs['gpu_cache_mib'] / 1024:.2f} GiB · RAM "
            f"{obs['ram_cache_mib'] / 1024:.2f} GiB · lectura directa de disco"
        )
        use = result["cache_use"]
        if use:
            total = use["hits"] + use["misses"]
            print(
                f"Uso de la caché en la prueba · {100 * use['hits'] / total:.1f} % de expertos ya en GPU · "
                f"{use['ram_hits']} recuperados de RAM · {use['disk_mib'] / 1024:.2f} GiB leídos del disco"
            )
        else:
            print("El motor no informó de los aciertos de la caché. Su uso no está comprobado.")
    show_integrity(result["integrity"])
    if len(result["results"]) == 1:
        print("Un solo reparto válido. No se ha demostrado ventaja sobre otra configuración.")
    if result["discarded"]:
        print(f"Descartados · {len(result['discarded'])}")


def measure(name, end, model, origin, args, log, settings=None, identity=None):
    log(f"Midiendo {name} · {compare.clean(model, 120)}")
    result = compare.run(end, args.rounds or 3, log)
    settings = {k: v for k, v in settings.items() if k not in ("file", "served")} if settings else None
    row = compare.keep(name, model, origin, args.rounds or 3, args.note, result, settings, identity)
    if args.json:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))
    else:
        log(
            "Medición guardada. Usa --compare para ver la tabla."
            + ("" if settings else " Cierra ese motor antes de medir otro.")
        )
    return 0


def talk(session, context, args, log):
    talk = Conversation(session, context, log)
    if args.ask:
        talk.ask(args.ask)
        return
    log("Recuerdo esta conversación hasta que salgas. /nueva empieza otra. Pulsa Intro para salir.")
    while True:
        try:
            message = input("\nPregunta > ").strip()
        except EOFError:
            break
        if not message:
            break
        if message.lower() in ("/nueva", "/nuevo"):
            talk.clear()
            log("Conversación nueva.")
            continue
        try:
            talk.ask(message)
        except Unanswered as exc:
            log(f"Planlock · {exc}")


def open_with(engine, path, args, log):
    context = max(args.context, compare.CONTEXT)
    with external.launch(engine, path, args.model, log, context) as (end, settings):
        talk(end, settings.get("context") or context, args, log)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.json and (args.run or args.ask is not None):
        p.error("--json no abre el chat")
    if args.pull and (args.plan or args.list or args.setup or not args.model):
        p.error("--pull requiere un modelo y no se admite en la vista previa")
    if args.verify and not args.model:
        p.error("--verify requiere un modelo")
    if args.sha256 is not None:
        args.sha256 = args.sha256.strip().lower().removeprefix("sha256:")
        if not re.fullmatch("[0-9a-f]{64}", args.sha256):
            p.error("--sha256 requiere 64 cifras hexadecimales")
        if args.plan or not args.model:
            p.error("--sha256 requiere un modelo y no se comprueba en la vista previa")
    if args.ask is not None and not args.ask.strip():
        p.error("Escribe una pregunta")
    engine, _, url = (args.measure or "").partition("=")
    managed, packed = False, None
    if args.measure is not None:
        if not compare.NAME.fullmatch(engine):
            p.error("--measure requiere un nombre corto, como polystrata=http://127.0.0.1:8080")
        own = engine.lower().startswith(("llama.cpp", "planlock"))
        managed = engine.lower() in external.NAMES and not url
        if not url and not own and not managed:
            p.error(f"Planlock no sabe arrancar {engine}. Arráncalo tú e indica su URL")
        if not url and own and not args.model:
            p.error("Indica un modelo para medir el motor de Planlock")
        if managed and args.served and args.model:
            p.error("--served elige un modelo ya instalado en ese motor. No indiques otro modelo")
        packed = external.FORMATS.get(engine.lower()) if managed else None
        if packed and (not args.model or args.sha256 or args.pull):
            title = external.NAMES[engine.lower()]
            p.error(f"{title} necesita la ruta de un archivo {packed[0]}, sin --pull ni --sha256")
        if managed and not args.model and engine.lower() not in ("polystrata", *external.ADDED):
            p.error("Indica un modelo para medir ese motor")
        if url and args.pull:
            p.error("--pull no se usa al medir un motor externo")
    if (args.served or args.note) and not args.measure or args.served and not (url or managed):
        p.error("--served y --note acompañan a --measure")
    chosen, args.context = args.context, args.context or compare.CONTEXT
    interactive = sys.stdin.isatty() and not args.json
    forced = args.engine if args.engine in external.OPEN else None
    if args.engine != "auto" and (args.measure or args.plan or args.verify or not args.model):
        p.error("--engine acompaña a un modelo que se va a ejecutar")
    if forced and (args.bench or args.json):
        p.error(f"Para medir ese motor usa --measure {forced}")
    if forced and not (args.ask or args.run or interactive):
        p.error("--engine necesita --ask o --run fuera de una consola")

    def log(msg):
        if not args.json:
            print(msg, flush=True)

    lock = None
    try:
        if not (args.list or args.plan or args.compare) and (args.model or args.setup or args.measure):
            lock = reserve()
        if args.setup:
            exe = setup()
            print(json.dumps({"engine": str(exe)}) if args.json else f"Motor disponible · {exe}")
            return 0
        if args.compare:
            compare.show(*compare.stored(), args.json)
            return 0
        if url:
            end = compare.Endpoint(url, os.environ.get("PLANLOCK_API_KEY"))
            served = end.choose(args.served)
            origin = compare.weights(args.model, end.weights_path(), log)
            return measure(engine, end, served, origin, args, log)
        if managed and not args.model:
            name = external.choose(engine.lower(), args.served)
            with external.serve(engine.lower(), name, log) as (end, settings):
                served = end.choose(settings.get("served"))
                origin = compare.weights(None, settings.get("file") or end.weights_path(), log)
                return measure(engine, end, served, origin, args, log, settings)
        if packed:
            file = external.pack(engine.lower(), args.model)
            context = max(args.context, compare.CONTEXT)
            with external.serve(engine.lower(), file, log, context) as (end, settings):
                end.choose()
                origin = compare.foreign(file, end.weights_path())
                return measure(engine, end, file.name, origin, args, log, settings)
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
        if not chosen and model.max_context:
            args.context = min(args.context, model.max_context)
        kinds = check_precision(args.model, model, args.accept_precision, log)
        if args.verify:
            report = dict(verify(model, log, True, args.sha256), precision=kinds)
            if args.json:
                print(json.dumps(report, ensure_ascii=False))
            else:
                show_integrity(report)
            return 0
        if managed:
            verify(model, log, expected=args.sha256)
            engine, context = engine.lower(), max(args.context, compare.CONTEXT)
            with external.launch(engine, path, args.model, log, context) as (end, settings):
                origin = compare.weights(args.model, settings.get("file") or end.weights_path(), log)
                code = choice.identity(engine)
                return measure(engine, end, args.model, origin, args, log, settings, code)
        if forced:
            verify(model, log, expected=args.sha256)
            open_with(forced, path, args, log)
            return 0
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
        log(f"{args.model} · {model.arch} · {model.size / 2**30:.2f} GiB · {len(model.layers)} bloques")
        if model.experts:
            log(f"{model.experts} expertos por capa MoE · {model.active} activos")
        log(f"RAM libre {host.ram.free / 1024:.2f} GiB · CPU {host.cores} hilos")
        for dev in host.devices:
            log(f"{dev.name} · {dev.description} · {dev.free / 1024:.2f} GiB libres")
        if args.plan:
            plans = candidates(model, host, args.context)
            overview["needs_header_copy"] = bool(model.rope_offset and "build 13815," in host.version)
            if args.json:
                print(
                    json.dumps(
                        dict(system=overview, candidates=[p.record() for p in plans]), ensure_ascii=False
                    )
                )
            else:
                log("Estimaciones con margen, pendientes de medición")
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
        checked = verify(model, log, expected=args.sha256)
        fits = not model.max_context or model.max_context >= compare.CONTEXT
        automatic = args.engine == "auto" and not args.measure and fits
        names = choice.rivals(args.accept_compression, log) if automatic else []
        if args.measure or names:
            # The comparison needs this context, and the profile measured with it serves the chat too.
            args.context = max(args.context, compare.CONTEXT)
        options = dict(
            context=args.context,
            rounds=args.rounds or 2,
            tokens=args.tokens,
            limit=args.limit,
        )
        problem = None
        try:
            model = adapt(model, host, log)
            plan, row, data, cached = calibrate(
                exe, host, model, options, log, args.refresh, args.metric, args.profile
            )
        except choice.PROBLEMS as exc:
            if not names:
                raise
            problem = exc
            log(f"{choice.OWN} no puede con este modelo · {exc}")
        code = choice.identity(choice.OWN, host.version)

        def own(record):
            """Measure Planlock's engine with its best placement, through the same API as the others."""
            log(f"Reparto · {plan.label}")
            with serve(exe, model, host, plan, args.context) as session:
                end = compare.Endpoint(
                    f"http://127.0.0.1:{session.port}", session.headers["Authorization"][7:]
                )
                end.choose()
                origin = dict(
                    sha256=checked["sha256"],
                    precision=kinds,
                    file=compare.label(path, args.model),
                    source="confirmados",
                )
                return record(end, origin, dict(kv="fp16", context=args.context))

        if args.measure:
            return own(
                lambda end, origin, settings: measure(
                    engine, end, args.model, origin, args, log, settings, code
                )
            )
        decision = None
        if names:

            def reference():
                sha = checked["sha256"]
                found = None if args.refresh else choice.known(choice.OWN, code, sha, args.context)
                return found or own(
                    lambda end, origin, settings: choice.measured(
                        choice.OWN, code, end, args.model, origin, args, log, settings
                    )
                )

            log("Motores instalados · " + ", ".join([choice.OWN, *names]))
            decision = choice.decide(
                names, path, args.model, checked["sha256"], args, log, None if problem else reference
            )
            if not decision["engine"]:
                raise RuntimeError(f"Ningún motor instalado puede con este modelo. {choice.OWN} · {problem}")
            if decision["engine"] != choice.OWN:
                if args.json:
                    text = dict(system=overview, choice=decision, integrity=dict(checked, precision=kinds))
                    print(json.dumps(text, ensure_ascii=False, allow_nan=False))
                    return 0
                print("\n" + "\n".join(choice.explain(decision)))
                if args.bench or not (
                    args.ask or args.run or (interactive and confirm("¿Ejecutar el modelo?"))
                ):
                    return 0
                open_with(decision["engine"], path, args, log)
                return 0
        result = dict(
            data,
            system=overview,
            cached=cached,
            selected=plan.record(),
            label=plan.label,
            observed=row["placement"],
            cache_use=row.get("cache_use"),
            profile=args.profile,
            metric=args.metric,
            fastest=winners(data["results"], args.metric),
            different_answers=differences(data["results"]),
            integrity=dict(checked, precision=kinds),
            choice=decision,
        )
        result["measured_at"] = row.get("measured_at", data["measured_at"])
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0
        render(result)
        if decision:
            print("\n" + "\n".join(choice.explain(decision)))
        if args.bench or not (args.ask or args.run or (interactive and confirm("¿Ejecutar el modelo?"))):
            return 0
        # The user can wait arbitrarily long at the prompt.
        current = probe(exe)
        require(
            fingerprint(current, model, data["protocol"]) == data["key"] and enough(plan, current, row),
            "El equipo, el modelo o la memoria disponible han cambiado. Repite el comando.",
        )
        log("Cargando la configuración seleccionada…")
        with serve(exe, model, current, plan, args.context) as session:
            talk(session, args.context, args, log)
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

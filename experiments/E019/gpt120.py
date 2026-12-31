"""GPT-OSS 120B. Offline execution on the Windows PC used for E0.19."""
import argparse
import hashlib
import math
from pathlib import Path
import re
from statistics import median
import time

from audit19 import identity, same_output
from bench19 import safe
from fetch120 import NAME, REVISION, SHA, SIZE, URL
from inventory19 import GIB, MIB, read, require, resources, tensors, write
from monitor19 import Monitor
from native19 import ExpertCache, chat, config, generate, placement, serve
from placement import probe, budget
from report19 import check

HEADER = "ab931ef553e32c03e325cb2c7b322b2f52dcb231b6cda088797e515467cfec2c"
BINARY = "ad7a9851f94ed5a7ce5166049c6e4dd4a1252a1c7476b9d65688fd9dbc9c9043"
MODEL = "gpt-oss:120b"
QUESTION = "En Python, ¿cuánto vale sum(range(1,11))? Responde solo con el número."
PROFILES = {
    "equilibrado": ExpertCache(11264, 12288),
    "automatico": "moe_fit_8g",
    "ligero": ExpertCache(9216, 6144),
    "intermedio": ExpertCache(10240, 12288),
}
INPUTS = [0, 1, 2, 3]


def identify(folder):
    path = folder / NAME
    receipt = read(folder / "verified120.json")
    stat = path.stat()
    require(receipt == dict(name=NAME, size=SIZE, sha256=SHA, revision=REVISION, url=URL,
                            mtime_ns=stat.st_mtime_ns) and stat.st_size == SIZE,
            "El modelo ha cambiado. Verifica los pesos con fetch120.py.")
    with path.open("rb") as f:
        require(hashlib.sha256(f.read(13022240)).hexdigest() == HEADER, "Cabecera alterada")
    offset, items = tensors(path)
    experts = [w for w in items if "_exps." in w["name"]]
    require(len(items) == 687 and len(experts) == 216 and all(w["shape"][-1] == 128 for w in experts),
            "Estructura del modelo inesperada")
    info = dict(model=MODEL, manifest=REVISION, blob="sha256:" + SHA, bytes=SIZE, metadata_bytes=offset,
                parameters=sum(math.prod(w["shape"]) for w in items), tensors=len(items),
                expert_bytes=sum(w["size"] for w in experts), expert_tensors=len(experts))
    return path, info


def runtime(exe, info):
    result = config(exe, info)
    require(result["binary"] == BINARY, "Cambió el motor de llama.cpp")
    return result


def allowed(name, b):
    if b["busy"]:
        return False
    if name == "automatico":
        return (b["vram_free"] >= 14*GIB and b["ram_free"] >= 18*GIB and
                b["commit_free"] >= b["vram_free"] + b["ram_free"])
    cache = PROFILES[name]
    return (b["vram_free"] >= cache.gpu_mib*MIB + 3584*MIB and
            b["ram_free"] >= cache.host_mib*MIB + 7*GIB and
            b["commit_free"] >= (cache.gpu_mib + cache.host_mib)*MIB + 10*GIB)


def wait_ready(name, wait=0):
    until = time.monotonic() + wait
    while True:
        samples = probe()
        b = budget(samples)
        if allowed(name, b):
            return samples
        message = (f"Sin margen para {name}. GPU ocupada = {b['busy']}. "
                   f"Libres GPU {b['vram_free']/GIB:.1f} GiB, RAM {b['ram_free']/GIB:.1f} GiB, "
                   f"compromiso {b['commit_free']/GIB:.1f} GiB.")
        if time.monotonic() >= until:
            raise RuntimeError(message)
        print(message, flush=True)
        time.sleep(min(20, max(0, until-time.monotonic())))


def observe(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    def value(pattern, cast=float):
        matches = re.findall(pattern, text, re.IGNORECASE)
        return cast(matches[-1]) if matches else None
    return dict(gpu_mib=value(r"Vulkan0 MoE cache size\s*=\s*([\d.]+) MiB"),
                host_mib=value(r"MoE host cache size\s*=\s*([\d.]+) MiB"),
                source_mib=value(r"for ([\d.]+) MiB of host experts"),
                gpu_slots=value(r"layers, mxfp4:\s+(\d+) slots", int),
                host_slots=value(r"layers, host:\s+(\d+) slots", int),
                direct="opened with unbuffered I/O" in text and "experts with direct I/O" in text)


def check_cache(name, observed):
    r = observed
    require(r["direct"] and all(r[k] and r[k]>0 for k in
            ("gpu_mib","host_mib","source_mib","gpu_slots","host_slots")),
            "No se confirmaron los tres niveles de memoria")
    require(r["gpu_slots"]+r["host_slots"] < 36*128 and
            58090 <= r["source_mib"] <= 58245, "Número de expertos inesperado")
    for tier in ("gpu", "host"):
        mib = r[tier+"_mib"]
        # b13815 reserves one extra device slot beyond the LRU (zero CPU share).
        # The host tier allocates only the usable slots.
        allocated = r[tier+"_slots"] + int(tier == "gpu")
        require(abs(allocated*r["source_mib"]/(36*128) - mib) < 0.02,
                "Tamaño y número de expertos incoherentes")
        if name != "automatico" or tier == "host":
            requested = 8192 if name=="automatico" else getattr(PROFILES[name], tier+"_mib")
            require(0 <= requested-mib < 16, "El motor no respetó la caché solicitada")


def expected(index):
    start = 2310+index*11
    value = " " + ", ".join(str(start+i) for i in range(6)) + ","
    return hashlib.sha256(value.encode()).hexdigest()


def trial(root, output, name, wait=0):
    path, info = identify(root/"120b")
    exe = root/"engine"/"llama-server.exe"
    cfg = runtime(exe, info)
    before = wait_ready(name, wait)
    output.mkdir(exist_ok=True, parents=True)
    log = output / (name+".log")
    trace = dict(key=name, info=info, runtime=cfg, mode="mmap", before=before, rows=[], resources=[])
    monitor = Monitor()
    print("Cargando", name, time.strftime("%H:%M:%S"), flush=True)
    try:
        with serve(exe, path, PROFILES[name], log, monitor=monitor, startup_timeout=360) as (url, load):
            trace["load_ms"] = load
            trace["ready"] = resources()
            trace["cache"] = observe(log)
            print(f"Motor listo en {load/1000:.2f} s", trace["cache"], flush=True)
            require(safe(trace["ready"]), "Recursos insuficientes al cargar")
            check_cache(name, trace["cache"])
            for index in INPUTS:
                row, _ = monitor.measure(generate, url, index)
                state = resources()
                trace["rows"].append(row)
                trace["resources"].append(state)
                print(f"{index} · {row['server_tps']:.3f} t/s · {row['ttft_ms']/1000:.2f} s al primer token"
                      f" · {row['read_bytes']/GIB:.2f} GiB leídos · {state['vram_free']/GIB:.2f} GiB VRAM"
                      f" y {state['ram_free']/GIB:.2f} GiB RAM libres · lista correcta = "
                      f"{row['output_sha256']==expected(index)}", flush=True)
                require(safe(state), "Margen insuficiente tras la petición")
            result, answer = monitor.measure(chat, url, QUESTION)
            trace["chat"] = dict(result, correct=answer.strip()=="55", state=resources())
            print("Consulta en español", trace["chat"], flush=True)
    finally:
        trace["monitor"] = monitor.summary
        if monitor.reason:
            trace["stopped"] = monitor.reason
        if log.exists():
            trace["placement"] = placement(log)
            write(output/(name+".json"), trace)


def review(name, trace):
    info, cfg = trace["info"], trace["runtime"]
    require(info["model"] == MODEL and info["manifest"] == REVISION and info["blob"] == "sha256:"+SHA
            and info["bytes"] == SIZE and info["parameters"] == 116829156672
            and info["tensors"] == 687 and info["expert_tensors"] == 216
            and info["expert_bytes"] == 61073326080, "Inventario de 120B inesperado")
    require(all(cfg[k] == info[k] for k in ("model", "manifest", "blob"))
            and cfg["binary"] == BINARY and cfg["context"] == 2048 and cfg["batch"] == 128
            and cfg["threads"] == 8 and cfg["backend"] == "Vulkan" and cfg["tokens"] == 24
            and trace["mode"] == "mmap", "Cambió la configuración del motor")
    require(allowed(name, budget(trace["before"])), "No había recursos al inicio")
    check_cache(name, trace["cache"])
    require(trace["placement"]["offloaded"] == [37,37], "Reparto de capas inesperado")
    result = check(dict(info=info,resources=trace["before"]), name, trace, INPUTS)
    require(result["valid"], "Mediciones incompletas o sin margen")
    for row in trace["rows"]:
        require(row["output_sha256"] == expected(row["index"]), "Continuación distinta de la esperada")
        require(abs(row["server_tps"]-23000/row["eval_ms"])<1e-4, "Velocidad incorrecta")
    conversation = trace["chat"]
    require(conversation["correct"] and conversation["finish"]=="stop"
            and 0 < conversation["first_visible_ms"] <= conversation["wall_ms"] < math.inf,
            "Respuesta de control incorrecta")
    require(all(r["read_bytes"]>0 and r["read_ops"]>0 for r in trace["rows"]+[conversation]),
            "Faltan lecturas del proceso")
    m = trace["monitor"]
    require(m["samples"]>0 and safe(trace["ready"]) and safe(conversation["state"])
            and identity(conversation["state"]) == identity(trace["before"][0])
            and safe(dict(m,temp=m["max_temp"])), "Fuera del margen de seguridad")
    result.pop("observed")
    result.update(cache=trace["cache"],monitor=m,
                  median_read_bytes=median(r["read_bytes"] for r in trace["rows"][1:]),
                  first_visible_ms=conversation["first_visible_ms"], chat_ms=conversation["wall_ms"])
    return result


def compare(folder, names):
    require(len(names) == len(set(names)) > 0, "Faltan perfiles o hay duplicados")
    traces = {n:read(folder/(n+".json")) for n in names}
    first = traces[names[0]]
    hardware = identity(first["before"][0])
    results = {}
    for name, trace in traces.items():
        require(trace["runtime"]==first["runtime"] and identity(trace["before"][0])==hardware,
                "No son comparables")
        results[name] = review(name, trace)
        require(same_output(first, trace), "Resultados no equivalentes")
    order = sorted(names, key=lambda n: results[n]["wall_ms"])
    return dict(order=order, hardware=hardware, runtime=first["runtime"], results=results)


def fits_again(name, b, before, minimum):
    # Leave additional desktop headroom even if the calibration itself was valid.
    margins = {"vram_free": 640*MIB, "ram_free": 3*GIB, "commit_free": 3*GIB}
    return allowed(name, b) and all(b[k] >= before[k]-minimum[k]+v for k,v in margins.items())


def select(root, exe, *, preferred=None):
    folder = root/"120b"
    require((folder/NAME).is_file() and (folder/"verified120.json").is_file(),
            "Falta completar la descarga y verificación de GPT-OSS 120B.")
    require((folder/"selection.json").is_file(), "Falta completar la calibración local de GPT-OSS 120B.")
    report = read(folder/"selection.json")
    require(report == compare(folder, report["order"]), "Los datos han cambiado")
    path, info = identify(folder)
    require(runtime(exe,info) == report["runtime"], "Motor sin validar")
    samples = probe()
    require(identity(samples[0]) == report["hardware"], "Cambió el equipo o el controlador")
    b = budget(samples)
    order = list(report["order"])
    if preferred in order:
        order.remove(preferred)
        order.insert(0, preferred)
    for name in order:
        row = report["results"][name]
        original = budget(read(folder/(name+".json"))["before"])
        if fits_again(name, b, original, row["monitor"]):
            return name, path
    raise ValueError("No queda memoria suficiente para los perfiles validados o la GPU está ocupada.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="Carpeta de datos E019")
    p.add_argument("out", type=Path, help="Nueva carpeta para las mediciones")
    p.add_argument("profiles", choices=list(PROFILES), nargs="+")
    p.add_argument("--wait", type=float, default=0, help="Espera máxima de recursos por perfil en segundos")
    p.add_argument("--audit", action="store_true", help="Validar los datos sin arrancar el motor")
    opts = p.parse_args()
    if not opts.audit:
        for profile in opts.profiles:
            trial(opts.folder.resolve(), opts.out, profile, opts.wait)
    selection = compare(opts.out, opts.profiles)
    if not opts.audit:
        write(opts.out/"selection.json", selection)
    else:
        require(selection == read(opts.out/"selection.json"), "Selección alterada")
    print("Orden por duración mediana", selection["order"])

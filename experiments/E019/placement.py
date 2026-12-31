"""Dense Qwen2.5 placement candidates. All sizes are in bytes."""
import time
from inventory19 import inspect, get, resources, require, write, MIB, GIB, MODEL

CTX = 2048
BATCH = 128
GPU_MARGIN = 1024*MIB
RAM_MARGIN = 2*GIB
COMMIT_MARGIN = 3*GIB
# Only in an explicit mmap trial. Some CPU-side weight pages may have to be reread.
MAX_FILE_BACKED = 2*GIB


def predict(info, layers, ctx=CTX):
    blocks = info["layers"]
    require(type(layers) is int and 0 <= layers <= len(blocks), "Número de bloques inválido")
    require(type(ctx) is int and 0 < ctx <= info["max_context"], "Contexto fuera de rango")
    # Keep embeddings and output on the host. Split a full FP16 KV by layer.
    vweights = sum(blocks[len(blocks)-layers:])
    cpuweights = info["bytes"]-info["metadata_bytes"]-vweights
    cache = ctx*info["kv_bytes_per_token_per_layer"]
    return dict(layers=layers, context=ctx, gpu_weights=vweights, ram_weights=cpuweights,
                gpu_kv=cache*layers, ram_kv=cache*(len(blocks)-layers),
                gpu_need=vweights+cache*layers+GPU_MARGIN,
                ram_need=cpuweights+cache*(len(blocks)-layers)+RAM_MARGIN)


def budget(samples):
    require(len(samples) >= 3, "Se necesitan tres lecturas de recursos")
    for field in ("gpu", "driver", "ram_total", "vram_total"):
        require(len({s[field] for s in samples}) == 1, "Cambió el equipo")
    return dict(vram_free=min(s["vram_free"] for s in samples),
                ram_free=min(s["ram_free"] for s in samples),
                commit_free=min(s["commit_free"] for s in samples),
                busy=max(s["util"] for s in samples) > 15 or max(s["temp"] for s in samples) >= 80)


def feasible(info, b, ctx=CTX, *, allow_disk=False):
    if b["busy"] or b["commit_free"] < COMMIT_MARGIN:
        return []
    choices = [predict(info, i, ctx) for i in range(1,len(info["layers"])+1)]
    extra = MAX_FILE_BACKED if allow_disk and b["ram_free"] >= 6*GIB else 0
    return [p for p in choices if p["ram_need"] <= b["ram_free"]+extra and p["gpu_need"] <= b["vram_free"]]


def choose(info, b, ctx=CTX, *, allow_disk=False):
    plans = feasible(info, b, ctx, allow_disk=allow_disk)
    if not plans:
        return []
    # Spread the tests, with extra weight on the highest safe GPU count.
    lo, hi = plans[0]["layers"], plans[-1]["layers"]
    candidates = sorted({hi, max(lo,hi-2), max(lo,hi-5)}, reverse=True)
    return ["auto", *candidates]


def probe():
    samples = []
    for _ in range(3):
        if samples:
            time.sleep(1)
        samples.append(resources())
    return samples


def environment(info):
    return dict(version=get("version")["version"], model=MODEL, manifest=info["manifest"],
                blob=info["blob"], context=CTX, batch=BATCH, quant=info["quant"])


def wait_idle(info, layers=None, wait=0, *, allow_disk=False):
    until = time.monotonic()+wait
    while True:
        samples = probe()
        b = budget(samples)
        plans = feasible(info, b, allow_disk=allow_disk)
        running = bool(get("ps")["models"])
        if not running and plans and (layers in (None, "auto") or layers in [p["layers"] for p in plans]):
            return samples
        if time.monotonic() >= until:
            raise RuntimeError(f"Se aplaza la prueba. Ollama ocupado={running}, GPU ocupada={b['busy']}, "
                               f"VRAM libre={b['vram_free']/GIB:.2f} GiB, RAM libre={b['ram_free']/GIB:.2f} GiB, "
                               f"bloques posibles={[x['layers'] for x in plans]}")
        time.sleep(3)


if __name__ == "__main__":
    import sys
    info = inspect()
    samples = probe()
    b = budget(samples)
    options = choose(info, b)
    plans = [predict(info,n) for n in range(65)]
    active = get("ps")["models"]
    print(samples[-1], "Ollama ocupado", bool(active))
    print("Opciones", options if not active else [])
    if len(sys.argv)>1:
        write(sys.argv[1], dict(hardware=samples, model=info, runtime=environment(info),
                                 options=options if not active else [], plans=plans))

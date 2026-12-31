"""Measure Ollama on the local loopback. Do not fetch models or replace existing work."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError

from inventory19 import api, get, inspect, resources, require, read, write, MIB, GIB, MODEL
from placement import BATCH, CTX, predict, choose, probe, budget, wait_idle, environment

TOKENS = 24


def prompt(index):
    start = 2300+index*11
    return (f"# sample {index:04d} in Python\n# Continue this list of consecutive integers up to {start+80}.\n"
            "values = [" + ", ".join(str(start+i) for i in range(10)) + ",")


def ask(key, index, custom=None):
    text = prompt(index) if custom is None else custom
    options = dict(temperature=0, seed=19019, num_ctx=CTX, num_predict=TOKENS if custom is None else 192,
                   num_batch=BATCH, use_mmap=True)
    if key != "auto":
        options["num_gpu"] = key
    body = dict(model=MODEL, prompt=text, raw=custom is None, stream=True, keep_alive="45s", options=options)
    start = time.perf_counter()
    parts, first, final = [], None, None
    with api("generate", body, 150) as response:
        for line in response:
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            if chunk.get("response"):
                if first is None:
                    first = time.perf_counter()
                parts.append(chunk["response"])
            if chunk.get("done"):
                final = chunk
                break
    wall = time.perf_counter()-start
    require(first is not None and final and final.get("eval_count",0)>0 and final.get("eval_duration",0)>0,
            "Respuesta incompleta")
    text_out = "".join(parts)
    measured = dict(index=index, input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    output_sha256=hashlib.sha256(text_out.encode()).hexdigest(),
                    tokens=final["eval_count"], reason=final.get("done_reason"),
                    prompt_tokens=final.get("prompt_eval_count"), eval_ns=final["eval_duration"],
                    load_ns=final.get("load_duration"), prompt_ns=final.get("prompt_eval_duration"),
                    tps=final["eval_count"]*1e9/final["eval_duration"],
                    ttft_ms=1000*(first-start), wall_ms=1000*wall)
    return measured, text_out


def resident(info):
    active = get("ps")["models"]
    require(len(active)==1 and active[0]["digest"].removeprefix("sha256:")==info["manifest"]
            and active[0]["name"]==MODEL, "Cambio de modelo o instancia de Ollama")
    row = active[0]
    require(row.get("context_length")==CTX and 0 < row["size_vram"] < row["size"],
            "No se verificó un reparto parcial en el contexto previsto")
    return {k:row[k] for k in ("name","digest","size","size_vram","context_length")}


def release(info):
    active = get("ps")["models"]
    if len(active)==1 and active[0]["name"]==MODEL and active[0]["digest"].removeprefix("sha256:")==info["manifest"]:
        get("generate", dict(model=MODEL, keep_alive=0, stream=False), 45)
        for _ in range(40):
            if not get("ps")["models"]:
                return
            time.sleep(.25)
        raise RuntimeError("Ollama sigue con el modelo en memoria")


def safe(state):
    return state["ram_free"] >= 1200*MIB and state["commit_free"] >= GIB and state["vram_free"] >= 384*MIB and state["temp"] < 83


def trial(info, key, indexes, wait, custom=None, *, allow_disk=False):
    samples = wait_idle(info, key, wait, allow_disk=allow_disk)
    require(inspect()["manifest"]==info["manifest"], "El modelo ha cambiado")
    require(not get("ps")["models"], "Hay otro modelo en memoria")
    plan = None if key=="auto" else predict(info, key)
    print(f"Iniciando {key} · VRAM libre {samples[-1]['vram_free']/GIB:.2f} GiB · RAM libre {samples[-1]['ram_free']/GIB:.2f} GiB", flush=True)
    record = dict(key=key, before=samples, plan=plan, rows=[], resources=[], resident=None)
    loaded = False
    try:
        for i in indexes:
            row, answer = ask(key, i, custom)
            loaded = True
            used = resident(info)
            if record["resident"] is None:
                record["resident"] = used
            require(record["resident"]==used, "Cambió la colocación durante la prueba")
            state = resources()
            record["rows"].append(row)
            record["resources"].append(state)
            print(f"  {i} · {row['tokens']} tokens · {row['tps']:.2f} t/s · primer token {row['ttft_ms']:.0f} ms · "
                  f"Ollama GPU {used['size_vram']/GIB:.2f} GiB · libres {state['vram_free']/GIB:.2f} GPU / "
                  f"{state['ram_free']/GIB:.2f} RAM", flush=True)
            if custom is not None:
                print(answer)
            if not safe(state):
                record["stopped"] = "Margen insuficiente tras la petición"
                break
    finally:
        if loaded:
            release(info)
    return record


def screen(out, wait, allow_disk=False):
    info = inspect()
    first = wait_idle(info, wait=wait, allow_disk=allow_disk)
    order = choose(info, budget(first),allow_disk=allow_disk)
    require(len(order)>=2, "Ninguna alternativa segura")
    out.mkdir(parents=True)
    write(out/"config.json", dict(runtime=environment(info), model=info, resources=first, order=order,
                                   tokens=TOKENS, inputs=[0,1,2,3], phase="screen", allow_disk=allow_disk))
    print("Configuraciones", order, flush=True)
    for k in order:
        try:
            row = trial(info, k, [0,1,2,3], 40, allow_disk=allow_disk)
            write(out/f"{k}.json", row)
            if row.get("stopped"):
                print("Se excluye", k, row["stopped"], flush=True)
        except (ValueError, RuntimeError, OSError, HTTPError) as err:
            detail = err.read(2000).decode(errors="replace") if isinstance(err,HTTPError) else str(err)
            write(out/f"error-{k}.json", dict(key=k, error=detail))
            print("Fallo", k, detail, flush=True)
            if k=="auto":
                raise
    print("Exploración finalizada.",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--allow-disk", action="store_true")
    args=p.parse_args()
    screen(args.out.resolve(), args.wait, args.allow_disk)

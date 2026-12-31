"""Launch a verified local plan on this PC. Single-turn local text requests, no persistent service."""
import argparse
from pathlib import Path
import tempfile
from inventory19 import GIB, MIB, read, require, local_gguf, MODEL, MOE, resources
from bench19 import safe
from placement import probe, budget
from lowram19 import compare
from mapping19 import native_plan, options
from native19 import serve, config, chat
from monitor19 import Monitor
from report19 import validate, identity, audit


def select(root, exe):
    result = validate(root/"qwen",root/"check")
    require(result == read(root/"check"/"validated.json"),"El informe de comprobación ha cambiado")
    cfg = read(root/"qwen"/"config.json")
    info = cfg["info"]
    path,manifest,blob = local_gguf(MODEL)
    require(manifest==info["manifest"] and blob==info["blob"] and config(exe,info)==cfg["runtime"],
            "Recalibra con el motor y los pesos actuales")
    samples = probe()
    b = budget(samples)
    require(identity(samples[0])==identity(cfg["resources"][0]),"Ha cambiado el equipo o el controlador")
    key = result["selected"]
    estimates = options(info,b)
    require(estimates and (key=="auto" or native_plan(info,key)["gpu_need"]<=b["vram_free"] and
                           native_plan(info,key)["ram_need"]<=b["ram_free"]),
            "No hay suficiente memoria libre o la GPU está ocupada")
    item = result["auto"] if key=="auto" else result["candidate"]
    mode = "mmap"
    if (root/"direct"/"result.json").is_file():
        comparison = compare(root)
        require(comparison==read(root/"direct"/"result.json"),"Ha cambiado la prueba de memoria")
        if comparison["extra_ram_free_gib"]>1 and comparison["wall_gain_pct"] >= -5:
            mode = "none"
            item = comparison["unmapped"]
    require(b["ram_free"] >= item["ram_delta"]+2*GIB and b["vram_free"] >= item["gpu_delta"]+640*MIB
            and b["commit_free"] >= (24 if mode=="none" else 18)*GIB,
            "No hay margen para repetir el reparto medido")
    return key,path,mode


def select_experts(root, exe, tiered):
    report = audit(root/"moe")
    require(report["results"]["moe_auto"]["valid"] and report["results"]["moe_tiers"]["valid"],
            "No se validaron ambas configuraciones de expertos")
    cfg = read(root/"moe"/"config.json")
    runtime = config(exe,cfg["info"])
    receipt = read(root/"gpt20.json")
    path = root/"gpt20.gguf"
    require(runtime["model"]==MOE and dict(runtime,repacked=receipt)==cfg["runtime"]
            and path.stat().st_size==receipt["bytes"], "Cambiaron los pesos o el motor")
    samples = probe()
    b = budget(samples)
    require(not b["busy"] and identity(samples[0])==report["hardware"],"Revisar el equipo o la ocupación")
    for key in (["moe_tiers"] if tiered else ["moe_auto","moe_tiers"]):
        r=report["results"][key]
        if (b["vram_free"]>=r["gpu_delta"]+GIB and b["ram_free"]>=max(10*GIB,r["ram_delta"]+2*GIB)
                and b["commit_free"]>=18*GIB):
            return key,path,"mmap"
    raise ValueError("No hay memoria disponible para la configuración medida")


def answer(url, question, *, timed=False, reuse_prefix=False):
    if timed:
        print("Procesando la pregunta. La respuesta puede tardar más de un minuto.", flush=True)
    stats, _ = chat(url, question, emit=True, reuse_prefix=reuse_prefix)
    if reuse_prefix and stats['cached_tokens'] is not None:
        print(f"Entrada reutilizada · {stats['cached_tokens']} de {stats['prompt_tokens']} tokens")
    if timed:
        print(f"Primer texto en {stats['first_visible_ms']/1000:.1f} s"
              f" · respuesta completa en {stats['wall_ms']/1000:.1f} s", flush=True)


def launch(root, question=None, model="qwen", tiered=False, *, preferred=None, reuse_on=None):
    exe=root/"engine"/"llama-server.exe"
    require(model=="gpt20" or not tiered,"La caché de expertos solo se aplica a GPT-OSS")
    monitor = None
    reuse = False
    if model=="gpt120":
        from gpt120 import select as select_large, PROFILES
        name, path = select_large(root, exe, preferred=preferred)
        reuse = name == reuse_on
        key, mode = PROFILES[name], "mmap"
        monitor = Monitor()
        if reuse:
            print("Reutilización del inicio común activa durante esta sesión.")
        elif preferred and preferred != name:
            print("El perfil solicitado no tiene margen. Se usa una alternativa validada sin reutilización.")
        print("GPT-OSS 120B · perfil", name, "· lectura de expertos bajo demanda")
    elif model=="gpt20":
        key,path,mode=select_experts(root,exe,tiered)
    else:
        key,path,mode=select(root,exe)
    if monitor:
        print("Cargando el modelo · contexto de 2.048 tokens · salida de hasta 256 tokens",flush=True)
    else:
        print("Cargando",model,"· configuración",key,"· contexto 2048 · --load-mode",mode,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp)/"run.log"
        with serve(exe,path,key,log,mode,monitor=monitor,startup_timeout=360 if monitor else 160) as (url,elapsed):
            if monitor:
                from gpt120 import check_cache, observe
                cache = observe(log)
                check_cache(name, cache)
                require(safe(resources()), "Sin margen para la primera pregunta")
                print(f"Caché de expertos en GPU {cache['gpu_mib']/1024:.2f} GiB y RAM {cache['host_mib']/1024:.2f} GiB")
            print(f"Listo en {elapsed/1000:.1f} segundos. Cada pregunta es independiente. Pulsa Intro para salir.")
            if question:
                answer(url,question,timed=monitor is not None,reuse_prefix=reuse)
            else:
                while True:
                    try:
                        message=input("\nPregunta > ").strip()
                    except EOFError:
                        break
                    if not message:
                        break
                    require(safe(resources()),"Margen insuficiente. Se cierra el motor.")
                    answer(url,message,timed=monitor is not None,reuse_prefix=reuse)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--pregunta")
    p.add_argument("--modelo",choices=("qwen","gpt20","gpt120"),default="qwen")
    p.add_argument("--memoria",action="store_true",help="Fuerza la caché de expertos de tres niveles")
    args=p.parse_args()
    try:
        launch(args.folder.resolve(),args.pregunta,args.modelo,args.memoria)
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(1, f"Planlock · {exc}\n")

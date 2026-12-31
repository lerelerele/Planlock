"""Launch the verified Qwen plan on this PC. Single-turn local text requests, no persistent service."""
import argparse
import json
from pathlib import Path
import tempfile
from inventory19 import GIB, MIB, read, require, local_gguf, MODEL, MOE, resources
from bench19 import safe
from placement import probe, budget
from lowram19 import compare
from mapping19 import native_plan, options
from native19 import serve, config, query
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


def answer(url, question):
    payload=dict(messages=[dict(role="user",content=question)],stream=True,max_tokens=256,
                 temperature=0,seed=19019,cache_prompt=False,reasoning_effort="low")
    seen = False
    finished = False
    with query(url,"v1/chat/completions",payload) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line.strip()==b"data: [DONE]":
                finished=True
                break
            part=json.loads(line[6:])
            require("error" not in part,"Error en la generación")
            for item in part["choices"]:
                token=item.get("delta",{}).get("content")
                if token:
                    seen = True
                    print(token,end="",flush=True)
    print()
    require(seen and finished,"Respuesta incompleta")


def launch(root, question=None, model="qwen", tiered=False):
    exe=root/"engine"/"llama-server.exe"
    require(model=="gpt20" or not tiered,"La caché de expertos solo se aplica a GPT-OSS")
    if model=="gpt20":
        key,path,mode=select_experts(root,exe,tiered)
    else:
        key,path,mode=select(root,exe)
    print("Cargando",model,"· configuración",key,"· contexto 2048 · --load-mode",mode,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        with serve(exe,path,key,Path(tmp)/"run.log",mode) as (url,elapsed):
            print(f"Listo en {elapsed/1000:.1f} segundos. Cada pregunta es independiente. Pulsa Intro para salir.")
            if question:
                answer(url,question)
            else:
                while True:
                    try:
                        message=input("\nPregunta > ").strip()
                    except EOFError:
                        break
                    if not message:
                        break
                    require(safe(resources()),"Margen insuficiente. Se cierra el motor.")
                    answer(url,message)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--pregunta")
    p.add_argument("--modelo",choices=("qwen","gpt20"),default="qwen")
    p.add_argument("--memoria",action="store_true",help="Fuerza la caché de expertos de tres niveles")
    args=p.parse_args()
    launch(args.folder.resolve(),args.pregunta,args.modelo,args.memoria)

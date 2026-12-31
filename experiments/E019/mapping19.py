"""Map llama.cpp b13815 -ngl counts, which include the output layer, to the actual tensor sizes."""
from inventory19 import require, MIB, MODEL
from placement import predict, CTX, COMMIT_MARGIN


def native_plan(info, ngl, ctx=CTX):
    require(info["model"]==MODEL and type(ngl) is int and 0<=ngl<=len(info["layers"])+1,
            "Número de capas de llama.cpp incorrecto")
    count=max(ngl-1,0)
    plan=predict(info,count,ctx)
    extra=(info["other"]["output.weight"]+info["other"]["output_norm.weight"]) if ngl else 0
    return dict(plan, ngl=ngl, repeating=count, output_on_gpu=bool(ngl),
                gpu_weights=plan["gpu_weights"]+extra, ram_weights=plan["ram_weights"]-extra,
                gpu_need=plan["gpu_need"]+extra,ram_need=plan["ram_need"]-extra)


def verify_placement(info, placement, requested):
    off=placement.get("offloaded")
    require(off and len(off)==2 and off[1]==len(info["layers"])+1 and
            (requested=="auto" or requested==off[0]),"No se pudo verificar el reparto")
    plan=native_plan(info,off[0])
    buffers=placement["buffers"]
    size=sum(r["mib"] for r in buffers if r["device"]=="Vulkan0")
    require(abs(size-plan["gpu_weights"]/MIB)<0.05, "Pesos de GPU distintos al plan calculado")
    return plan


def options(info, b):
    if b["busy"] or b["commit_free"]<COMMIT_MARGIN:
        return []
    valid=[]
    for n in range(1,len(info["layers"])+2):
        p=native_plan(info,n)
        if p["ram_need"]<=b["ram_free"] and p["gpu_need"]<=b["vram_free"]:
            valid.append(n)
    if not valid:
        return []
    hi=valid[-1]
    return ["auto",*sorted({max(valid[0],hi-s) for s in (0,2,4,6)}, reverse=True)]

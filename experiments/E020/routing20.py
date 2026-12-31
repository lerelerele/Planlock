"""MCT1 reader and causal, offline expert forecasts for GPT-OSS 120B b13815."""
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
import re
import struct
from run20 import read, require

LAYERS = 36
EXPERTS = 128
ACTIVE = 4
MATRIX_BYTES = 4406400
EXPERT_BYTES = 3*MATRIX_BYTES
HEADER = struct.Struct("<4s6I36I2d3QI3Q")
RECORD = struct.Struct("<iii")


def frames(data):
    """Keep only complete single-token blocks. Large prefill may bypass the tracer."""
    require(len(data)>=HEADER.size, "Cabecera MCT1 incompleta")
    h=HEADER.unpack_from(data)
    require(h[:7]==(b"MCT1",LAYERS,ACTIVE,1,0,EXPERTS,LAYERS)
            and h[7:43]==tuple(range(LAYERS)), "Topología de expertos inesperada")
    require(h[43]==h[44] and h[43]>0 and h[45]==h[46]==LAYERS*EXPERTS*EXPERT_BYTES
            and h[48]==3 and h[49:]==(MATRIX_BYTES,)*3, "Formato de experto inesperado")
    pos=HEADER.size
    block=[]
    while pos<len(data):
        require(pos+RECORD.size<=len(data), "Registro truncado")
        layer, used, n = RECORD.unpack_from(data,pos)
        pos+=RECORD.size
        require(used==ACTIVE and 0<n<=128*used and n%used==0 and pos+4*n<=len(data),
                "Longitud de selección incorrecta")
        ids=struct.unpack_from("<"+str(n)+"i",data,pos)
        require(all(0<=expert<EXPERTS for expert in ids)
                and all(len(set(ids[i:i+used]))==used for i in range(0,n,used)),
                "Experto inválido o duplicado")
        pos+=4*n
        if layer==0 and block:
            # Input-only chunks skip the last layer, including the single token after restoring SWA.
            require(len(block)==LAYERS-1 and len({len(v) for v in block})==1,
                    "Bloque incompleto fuera del procesamiento de entrada")
            block=[]
        require(layer==len(block)<LAYERS, "Secuencia de capas incompleta")
        block.append(ids)
        if len(block)==LAYERS:
            if all(len(x)==ACTIVE for x in block):
                yield tuple(block)
            block=[]
    require(not block, "Falta el final de la traza")


def sequences(data,trial):
    require(len(data)==trial["trace_bytes"] and sha256(data).hexdigest()==trial["trace_sha256"],
            "Traza alterada")
    decoded=list(frames(data))
    result=[]
    cursor=0
    for row in trial["rows"]:
        length=row["generated"]-1
        require(length>0 and cursor+length<=len(decoded), "Faltan tokens")
        result.append(decoded[cursor:cursor+length])
        cursor+=length
    require(cursor==len(decoded), "No coincide la contabilidad de tokens")
    return result


def estimate(questions, slots):
    """Train on two queries and freeze. A shared, exclusive, decode-only LRU is a proxy."""
    require(len(questions)==4 and all(questions) and 0<slots<LAYERS*EXPERTS, "Muestra inválida")
    counts=[Counter() for _ in range(LAYERS)]
    transitions=defaultdict(Counter)
    cache=OrderedDict()
    def remember(layer, selected):
        for expert in selected:
            key=(layer,expert)
            cache[key]=None
            cache.move_to_end(key)
            if len(cache)>slots:
                cache.popitem(last=False)

    for question in questions[:2]:
        for token in question:
            for layer,selected in enumerate(token):
                counts[layer].update(selected)
                if layer:
                    for context in token[layer-1]:
                        transitions[layer,context].update(selected)
                remember(layer,selected)
    scores={name:dict(issued=0,useful=0) for name in ("frequency","previous_layer")}
    misses=overlap=compared=lookups=0
    for question in questions[2:]:
        last=None
        for token in question:
            for layer in range(LAYERS):
                # Predict before observing this layer. Only the current preceding layer is known.
                candidates={}
                if layer:
                    local=Counter()
                    for context in token[layer-1]:
                        local.update(transitions.get((layer,context),{}))
                    for name,model in [("frequency",counts[layer]),("previous_layer",local)]:
                        cold=(expert for expert in model if (layer,expert) not in cache)
                        candidates[name]=max(cold,key=lambda e:(model[e],-e),default=None)
                selected=token[layer]
                if layer:
                    missing={e for e in selected if (layer,e) not in cache}
                    misses+=len(missing)
                    lookups+=len(selected)
                    for name,prediction in candidates.items():
                        if prediction is not None:
                            scores[name]["issued"]+=1
                            scores[name]["useful"]+=int(prediction in missing)
                if last is not None:
                    overlap+=len(set(last[layer]).intersection(selected))
                    compared+=len(selected)
                remember(layer,selected)
            last=token
    for s in scores.values():
        s["precision"]=s["useful"]/s["issued"] if s["issued"] else None
        s["coverage"]=s["useful"]/misses if misses else None
        s["wasted_bytes"]=(s["issued"]-s["useful"])*EXPERT_BYTES
    return dict(training_steps=sum(map(len,questions[:2])),test_steps=sum(map(len,questions[2:])),
                consecutive_overlap=overlap/compared if compared else None,
                expert_bytes=EXPERT_BYTES,proxy_slots=slots,proxy_lookups=lookups,
                proxy_misses=misses,predictions=scores,live_prefetch=False)


def analyze(folder):
    result={}
    trials={}
    for name in ("base","reuse"):
        trace=read(folder/f"cal-{name}.json")
        data=(folder/f"cal-{name}.mct").read_bytes()
        groups=sequences(data,trace)
        trials[name]=groups
        c=trace["cache"]
        result[name]=estimate(groups,c["gpu_slots"]+c["host_slots"])
        log=(folder/f"cal-{name}.log").read_text(encoding="utf-8",errors="replace")
        io=re.findall(r"llama_moe_cache: direct I/O: ([0-9.]+) MiB read",log)
        require(len(io)==1 and "disabled after a failed read" not in log,"Falta el contador de lectura directa")
        result[name]["engine_total_direct_mib"]=float(io[0])
    result["same_decoding_routes"]=trials["base"]==trials["reuse"]
    changes=[]
    for a,b in zip(trials["base"],trials["reuse"],strict=True):
        if len(a)!=len(b):
            changes.append(None)
            continue
        pairs=[(x,y) for rowa,rowb in zip(a,b) for x,y in zip(rowa,rowb)]
        changes.append(dict(layers=len(pairs),changed_sets=sum(set(x)!=set(y) for x,y in pairs),
                            changed_experts=sum(len(set(x)-set(y)) for x,y in pairs)))
    result["route_changes"]=changes
    return result

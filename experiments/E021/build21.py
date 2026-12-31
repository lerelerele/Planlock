from pathlib import Path
import os,sys,hashlib,subprocess
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"E020"))
from routing20 import sequences,read
SHA="bd3e559b3ae26e27ce69ba61766e603b639772114ff0ed84b17a935e53b62003"

def edit(src,old,new):
    if src.count(old)!=1:
        raise ValueError("Ancla de código inesperada")
    return src.replace(old,new)

def policy(src):
    code=(here/"policy21.h").read_text(encoding="utf-8-sig").strip()
    src=edit(src,"    struct fill {","\n".join("    "+s for s in code.splitlines())+"\n\n    struct fill {")
    src=edit(src,"std::vector<fill> & cpu, size_t & n_hit) {",
             "std::vector<fill> & cpu, size_t & n_hit, const moe_cache_lru * gpu = nullptr, int mode = 0) {")
    return edit(src,"const int32_t s = victim(il);","const int32_t s = planlock_slot(il, gpu, mode);")

def prepare(folder, data):
    src=(folder/"original.cpp").read_bytes()
    assert hashlib.sha256(src).hexdigest()==SHA
    src=src.decode("utf-8")
    cl=policy(src[src.index("struct moe_cache_lru {"):src.index("using llama_moe_cache_scales")])
    (folder/"cache_class.h").write_text(cl,encoding="utf-8")
    for tag in ("base","reuse"):
        trace=sequences((data/f"cal-{tag}.mct").read_bytes(), read(data/f"cal-{tag}.json"))
        with (folder/f"{tag}.txt").open("w") as out:
            for i,question in enumerate(trace):
                for j,token in enumerate(question):
                    for layer,keys in enumerate(token):
                        print(i,j,layer,*keys,file=out)

def simulate(folder):
    result={}
    for tag in ("base","reuse"):
        result[tag]={}
        for mode in range(8):
            text=subprocess.check_output([str(folder/"replay.exe"),str(mode),str(folder/(tag+".txt"))],text=True)
            rows=[dict(zip(("query","lookups","gpu_misses","disk_misses","duplicates","peak"),map(int,s.split()),strict=True)) for s in text.splitlines()]
            assert len(rows)==4 and all(r['query']==i for i,r in enumerate(rows))
            result[tag][str(mode)]=rows
            print(tag,mode,sum(x["disk_misses"] for x in rows),[x["disk_misses"] for x in rows],[x["duplicates"] for x in rows])
    return result

def instrument(folder):
    source=(folder/"original.cpp").read_bytes()
    if hashlib.sha256(source).hexdigest()!=SHA:
        raise ValueError("Se necesita el código fuente original de llama.cpp 68ce80193")
    src=policy(source.decode("utf-8"))
    src=edit(src,"    std::vector<moe_cache_lru::fill> host_fills;",r'''    std::vector<moe_cache_lru::fill> host_fills;
    const bool pl_on = std::getenv("PLANLOCK_RESIDENT") &&
            std::strcmp(std::getenv("PLANLOCK_RESIDENT"), "7") == 0;
    const bool pl_log = std::getenv("PLANLOCK_COUNTERS") &&
            std::strcmp(std::getenv("PLANLOCK_COUNTERS"), "1") == 0;
    size_t pl_device = 0, pl_misses = 0, pl_bytes = 0, pl_next = 0;

    bool pl_shape(const group & g) const {
        return g.n_slots == 811 && g.n_host_slots == 974 && g.layers.size() == 36 &&
            g.lru.n_expert == 128 && g.host_lru.n_expert == 128 &&
            g.lru.clock.size() == g.host_lru.clock.size() && cpu_share == 0;
    }
''')
    src=edit(src,"const std::vector<moe_cache_lru::fill> & device_fills) {",
                   "const std::vector<moe_cache_lru::fill> & device_fills, bool active) {")
    src=edit(src,"}, host_fills, no_cpu, n_hit)) {",
                   "}, host_fills, no_cpu, n_hit, active ? &gl.lru : nullptr, active ? 7 : 0)) {")
    src=edit(src,"        const bool use_host_cache = !fills.empty() && prepare_host_cache(pil, g, fills);",
             r'''        const bool pl_step = n_tokens == 1 && pil == il && n_used == 4 &&
                &g == &host_tier(g) && !is_borrowed(l.ig) && pl_shape(g);
        if (pl_log && pl_step && il == 0) {
            pl_next = pl_device = 0;
            pl_misses = stats_host.misses;
            pl_bytes = stats_host.bytes;
        }
        const bool use_host_cache = !fills.empty() && prepare_host_cache(pil, g, fills, pl_on && pl_step);''')
    src=edit(src,"        st.bytes  += bytes;",r'''        st.bytes  += bytes;
        if (pl_log && pl_step && pl_next == (size_t)il) {
            pl_device += fills.size();
            if (++pl_next == 36) {
                size_t redundant = 0;
                for (const int32_t key : g.host_lru.key_of) {
                    if (key >= 0 && in_device_cache(g.host_lru.key_layer(key),g.host_lru.key_expert(key))) {
                        ++redundant;
                    }
                }
                LLAMA_LOG_INFO("Planlock21 step mode=%d gpu=%zu disk=%zu bytes=%zu duplicate=%zu fallback=%zu\n",
                    pl_on ? 7 : 0, pl_device, stats_host.misses - pl_misses, stats_host.bytes - pl_bytes,
                    redundant, stats_host.fallback_experts);
            }
        }''')
    src=edit(src,"        if (const char * path = getenv(\"LLAMA_MOE_CACHE_TRACE\");",
        r'''        LLAMA_LOG_INFO("Planlock21 mode=%d counters=%d\n",pl_on ? 7 : 0,pl_log ? 1 : 0);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE");''')
    # A partial single-token SWA restore can end at layer 34 and the output
    # of a later multi-token prefill can be a lone layer 35. Never splice them.
    src=edit(src,"        if (pl_log && pl_step && il == 0) {",r'''        if (pl_log && (!pl_step || (size_t)il != pl_next)) {
            pl_next = 36;
        }
        if (pl_log && pl_step && il == 0) {''')
    src=edit(src,"        group & tier = host_tier(groups[layers[b->il].ig]);",
                 "        if (pl_log) pl_next = 36;\n        group & tier = host_tier(groups[layers[b->il].ig]);")
    (folder/"src/src/llama-moe-cache.cpp").write_bytes(src.encode("utf-8"))

REVISION="68ce80193ffd7c679953756ccc2c1d6486b7ad9d"

def extract(archive,folder):
    """Use a separate, pinned upstream source tree. No writes in the installed engine."""
    import zipfile
    if hashlib.sha256(archive.read_bytes()).hexdigest()!="54bc68b2bb624b507ed4838c5843aa328fb8d23543a7a4c6a77e2d85b438aafe":
        raise ValueError("Este ZIP no coincide con el código fuente del ensayo")
    with zipfile.ZipFile(archive) as z:
        if z.comment!=REVISION.encode():
            raise ValueError("Revisión inesperada")
        source=folder/"src"
        source.mkdir(parents=True,exist_ok=False)
        for name in z.namelist():
            rel=Path(*Path(name).parts[1:])
            if not rel.parts or name.endswith("/"):
                continue
            if (rel.parts[0] not in ("src","include") and
                    not rel.as_posix().startswith("ggml/include/") and rel.as_posix()!="LICENSE"):
                continue
            dest=source/rel
            if not dest.resolve().is_relative_to(source.resolve()):
                raise ValueError("Ruta de extracción inválida")
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as original,dest.open("xb") as new:
                new.write(original.read())
    raw=(source/"src/llama-moe-cache.cpp").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Versión de la caché incompatible")
    (folder/"original.cpp").write_bytes(raw)


def benchmark(folder,replay,rounds=12):
    from statistics import median
    data={}
    for tag in ("base","reuse"):
        lines=subprocess.check_output([str(folder/"replay.exe"),"7",str(folder/(tag+".txt")),str(rounds)],text=True)
        parts={0:[],7:[]}
        for n,line in enumerate(lines.splitlines()):
            i,m,misses,ns=map(int,line.split())
            if i!=n//2 or m!=(7 if (i+n%2)%2 else 0) or ns<=0:
                raise ValueError("Serie de tiempo de CPU incompleta")
            if misses!=sum(x["disk_misses"] for x in replay[tag][str(m)]):
                raise ValueError("Cambió la simulación")
            parts[m].append(ns)
        if any(len(part)!=rounds for part in parts.values()):
            raise ValueError("Faltan repeticiones")
        data[tag]=dict(rounds=rounds,steps=86,base_ns=parts[0],plan_ns=parts[7],
                       extra_ms_per_step=median(b-a for a,b in zip(parts[0],parts[7]))/(86*1e6))
    return data

if __name__=="__main__":
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--replay",action="store_true")
    args=p.parse_args()
    if args.replay:
        with (args.folder/"replay.json").open("x",encoding="utf-8") as f:
            report=simulate(args.folder)
            json.dump(report,f,indent=2)
        with (args.folder/"cpu.json").open("x",encoding="utf-8") as f:
            json.dump(benchmark(args.folder,report),f,indent=2)
    else:
        extract(args.archive,args.folder)
        prepare(args.folder,args.data/"E020")
        instrument(args.folder)

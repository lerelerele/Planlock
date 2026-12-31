"""Read-only, unbuffered Windows I/O sample on real MXFP4 expert matrices."""
import ctypes as C
from ctypes import wintypes as W
import random
import statistics
import time
from inventory19 import inspect, MOE, MIB, local_gguf, write, require


def spans(info, seed=19019):
    # Synthetic routing only. Read one active set of expert weights for each layer.
    rng = random.Random(seed)
    count = info["expert_count"]
    active = [rng.sample(range(count), info["active"]) for _ in info["layers"]]
    result = []
    for t in info["expert_tensors"]:
        if not t["name"].endswith(".weight"):
            continue
        i = int(t["name"].split(".")[1])
        require(t["shape"][-1] == count and t["size"] % count == 0, "Bloque no divisible")
        size = t["size"]//count
        for expert in active[i]:
            offset = t["offset"] + size*expert
            start = offset//4096*4096
            end = ((offset+size+4095)//4096)*4096
            require(0 <= start < end <= info["bytes"], "Lectura fuera del archivo")
            result.append((i, start, end-start))
    result.sort(key=lambda x:x[0])
    require(len(result) > 0, "Sin matrices para medir")
    return result


def direct(path, blocks):
    k = C.WinDLL("kernel32", use_last_error=True)
    def func(name, result, *args):
        f = getattr(k, name)
        f.restype, f.argtypes = result, args
        return f
    create = func("CreateFileW", W.HANDLE, W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE)
    close = func("CloseHandle", W.BOOL, W.HANDLE)
    seek = func("SetFilePointerEx", W.BOOL, W.HANDLE, C.c_int64, W.LPVOID, W.DWORD)
    read = func("ReadFile", W.BOOL, W.HANDLE, W.LPVOID, W.DWORD, C.POINTER(W.DWORD), W.LPVOID)
    handle = create(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if handle == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        memory = C.create_string_buffer(max(s[2] for s in blocks)+4096)
        address = (C.addressof(memory)+4095) & ~4095
        got = W.DWORD()
        latencies = []
        start = time.perf_counter()
        for _, offset, size in blocks:
            tic = time.perf_counter()
            if not seek(handle, offset, None, 0) or not read(handle, address, size, C.byref(got), None):
                raise C.WinError(C.get_last_error())
            require(got.value == size, "Lectura incompleta")
            latencies.append(1000*(time.perf_counter()-tic))
        elapsed = time.perf_counter()-start
        total = sum(s[2] for s in blocks)
        return dict(bytes=total, seconds=elapsed, mib_s=total/MIB/elapsed, median_ms=statistics.median(latencies),
                    operations=len(blocks), latencies_ms=latencies)
    finally:
        close(handle)


if __name__ == "__main__":
    import sys
    info = inspect(MOE)
    path, _, blob = local_gguf(MOE)
    require(blob == info["blob"], "Los pesos han cambiado")
    rounds = [direct(path, spans(info, seed)) for seed in range(19019,19022)]
    report = dict(model=MOE, blob=blob, method="Windows FILE_FLAG_NO_BUFFERING; QD1; synthetic routes",
                  first_seed=19019, trials=rounds, median_mib_s=statistics.median(s["mib_s"] for s in rounds))
    write(sys.argv[1], report)
    print([(r["operations"], round(r["bytes"]/MIB,2), round(r["seconds"],3), round(r["mib_s"])) for r in rounds])

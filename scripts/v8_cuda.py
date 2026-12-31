"""Single-device CUDA retention and reassembly check. No network or NCCL."""
import argparse
import ctypes as c
import os
from pathlib import Path
from planlock_v4 import write
from planlock_v5 import read, require, bundle
from planlock_v7 import optimize


def check(status):
    if status:
        raise RuntimeError(f"CUDA runtime error {status}")


def run(cuda, n, keep):
    import numpy as np
    # Two local halves of a flattened weight and bias for each linear layer.
    size = 4*n*(n+1)
    rng = np.random.default_rng(8000+n)
    original = [rng.standard_normal(n*(n+1),dtype=np.float32) for i in range(6)]
    host = np.empty_like(original[0])
    allocated = set()
    def alloc(length):
        ptr = c.c_void_p()
        check(cuda.cudaMalloc(c.byref(ptr),c.c_size_t(length)))
        allocated.add(ptr.value)
        return ptr.value
    def free(ptr):
        check(cuda.cudaFree(c.c_void_p(ptr)))
        allocated.remove(ptr)
    def copy(dst,src,length,kind):
        check(cuda.cudaMemcpy(c.c_void_p(dst),c.c_void_p(src),c.c_size_t(length),kind))
    try:
        halves = {}
        for i in range(6):
            for j in range(2):
                ptr = alloc(size//2)
                copy(ptr,original[i].ctypes.data+j*size//2,size//2,1)
                halves[i,j] = ptr
        cached = {}
        assemblies = peak = 0
        for forward in (True,False):
            for i in (range(6) if forward else reversed(range(6))):
                if i not in cached:
                    cached[i] = alloc(size)
                    for j in range(2):
                        copy(cached[i]+j*size//2,halves[i,j],size//2,3)
                    assemblies += 1
                peak = max(peak,len(cached)*size)
                copy(host.ctypes.data,cached[i],size,2)
                require(np.array_equal(host,original[i]),"Parameter mismatch")
                if not forward or str(i) not in keep:
                    free(cached.pop(i))
            if forward:
                retained = len(cached)*size
        check(cuda.cudaDeviceSynchronize())
        return dict(assemblies=assemblies,device_copy_bytes=assemblies*size,
                    retained_bytes=retained,peak_assembled_bytes=peak,verified_buffers=12)
    finally:
        for ptr in list(allocated):
            free(ptr)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("plans",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--bin",type=Path,required=True)
    a=p.parse_args()
    with os.add_dll_directory(str(a.bin.resolve())):
        cuda=c.WinDLL(str(a.bin.resolve()/"cudart64_13.dll"))
        check(cuda.cudaSetDevice(0))
        result={}
        for width in (256,512,1024):
            path=a.plans/str(width)
            d=read(path/"decision.json")
            plan=bundle([read(path/f"base-{i}.json") for i in range(2)],f"linear6-{width}")
            require(optimize(plan,d["budget_per_rank"])==d,"Decision mismatch")
            baseline=run(cuda,width,{})
            candidate=run(cuda,width,d["reshard_after_forward"])
            require(candidate["retained_bytes"]==d["additional_padded_bytes_per_rank"],"Allocation mismatch")
            require(baseline["assemblies"]-candidate["assemblies"]==d["saved_calls_per_rank"],"Count mismatch")
            result[str(width)]=dict(base=baseline,optimized=candidate)
        write(a.output,result)
        print(result)

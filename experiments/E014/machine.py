"""Read local compute inventory without user names, serial numbers or host identifiers."""
import csv
import os
import platform
import subprocess
from protocol import require


def smi(*args):
    try:
        return subprocess.check_output(["nvidia-smi",*args],text=True,timeout=8,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.SubprocessError):
        return ""


def inventory():
    fields="name,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max,driver_version"
    out=smi("--query-gpu="+fields,"--format=csv,noheader,nounits")
    if not out:
        out=smi("--query-gpu=name,memory.total,memory.free,driver_version","--format=csv,noheader,nounits")
    dev=[]
    for row in csv.reader(out.splitlines(),skipinitialspace=True):
        if len(row)==4:
            row=row[:3]+[None,None,row[3]]
        if len(row)==6:
            dev.append(dict(model=row[0],memory_mib=row[1],free_mib=row[2],pcie_gen_max=row[3],
                            pcie_width_max=row[4],driver=row[5]))
    links=[]
    for line in smi("topo","-m").splitlines():
        p=line.split()
        if p and p[0]==f"GPU{len(links)}" and len(p)>len(dev):
            links.append(p[1:1+len(dev)])
    return dict(devices=dev,links=links if len(links)==len(dev) else [])


def hardware(gpu):
    import torch
    info=inventory()
    if gpu:
        require(torch.cuda.device_count()==2 and torch.distributed.is_nccl_available(),"Se necesitan dos GPU visibles y NCCL")
        devices=[dict(model=torch.cuda.get_device_name(i),memory=torch.cuda.get_device_properties(i).total_memory,
                      capability=list(torch.cuda.get_device_capability(i))) for i in range(2)]
        require(len(info["devices"])==2 and [d["model"] for d in devices]==[d["model"] for d in info["devices"]],
                "No se puede asociar el inventario a los dos dispositivos CUDA")
    else:
        devices=[]
    return dict(gpu=gpu,devices=devices,topology=info["links"] if gpu else [],
                capabilities=[{k:v for k,v in d.items() if k!="free_mib"} for d in info["devices"]] if gpu else [],
                torch=str(torch.__version__),cuda=torch.version.cuda if gpu else None,
                nccl=list(torch.cuda.nccl.version()) if gpu else None,python=platform.python_version(),
                platform=platform.system(),cpu=platform.processor(),cpu_count=os.cpu_count(),
                threads=torch.get_num_threads(),
                settings={k:os.environ.get(k) for k in ("TORCH_COMPILE_DISABLE","PYTORCH_CUDA_ALLOC_CONF",
                          "PYTORCH_ALLOC_CONF","NCCL_P2P_DISABLE","NCCL_SHM_DISABLE","NCCL_ALGO")},
                backend="nccl" if gpu else "gloo")

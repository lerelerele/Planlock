"""Repackage the installed Ollama GPT-OSS 20B as a separate b13815-compatible GGUF.
Keep the local tensor bytes, dtypes and layout. Use the ggml-org 20B vocabulary and metadata.
"""
import argparse
import hashlib
import io
from pathlib import Path
import struct
import urllib.request
from inventory19 import MOE, local_gguf, require, tensors, write

URL="https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf"
HEADER=13008288
REFERENCE="e2c0bbc8349f9572fc7cb7b1035f3d61985a802ccb93c394f41b9a0b3399db07"
LOCAL="sha256:e7b273f9636059a689e3ddcab3716e4f65abe0143ac978e46673ad0e52d09efb"


def ref_header(path=None):
    if path:
        with path.open("rb") as f:
            data=f.read(HEADER)
    else:
        req=urllib.request.Request(URL, headers={"Range":f"bytes=0-{HEADER-1}"})
        with urllib.request.urlopen(req,timeout=60) as res:
            data=res.read(HEADER)
    require(hashlib.sha256(data).hexdigest()==REFERENCE, "Ha cambiado la cabecera de referencia")
    return data


def name_for(name):
    if name.endswith(".attn_sinks"):
        return name+".weight"
    return name.replace(".attn_out.",".attn_output.").replace(".ffn_norm.",".post_attention_norm.")


def head_for(reference, weights, start):
    f=io.BytesIO(reference)
    def get(fmt):
        return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
    def skip(t, count):
        if t==8:
            for _ in range(count):
                f.seek(get("Q"),1)
        elif t==9:
            skip(get("I"),get("Q"))
        else:
            f.seek((1,1,2,2,4,4,4,1,0,0,8,8,8)[t]*count,1)
    require(f.read(4)==b"GGUF" and get("I")==3 and get("Q")==len(weights), "Cabecera incompatible")
    for _ in range(get("Q")):
        skip(8,1)
        skip(get("I"),1)
    out=io.BytesIO()
    out.write(reference[:f.tell()])
    schema={}
    for _ in range(len(weights)):
        name=f.read(get("Q")).decode()
        shape=[get("Q") for _ in range(get("I"))]
        schema[name]=(shape,get("I"))
        get("Q")
    for item in weights:
        name=name_for(item["name"])
        shape,dtype=schema.pop(name)
        require(item["shape"]==shape and (item["dtype"]==dtype or (item["dtype"],dtype)==(30,8)),
                f"Tensor incompatible {name}")
        label=name.encode()
        out.write(struct.pack("<Q",len(label))+label+struct.pack("<I",len(shape)))
        out.write(struct.pack("<"+"Q"*len(shape),*shape))
        out.write(struct.pack("<IQ",item["dtype"],item["offset"]-start))
    require(not schema, "Faltan tensores")
    out.write(b"\x00"*((-out.tell())%32))
    return out.getvalue()


def convert(dest, reference=None):
    path,manifest,blob=local_gguf(MOE)
    require(blob==LOCAL,"Este adaptador solo admite los pesos de Ollama comprobados")
    original_size,weights=tensors(path)
    data=head_for(ref_header(reference),weights,original_size)
    original=hashlib.sha256()
    payload=hashlib.sha256()
    with path.open("rb") as src, dest.open("xb") as target:
        original.update(src.read(original_size))
        target.write(data)
        while chunk:=src.read(8*1024**2):
            target.write(chunk)
            original.update(chunk)
            payload.update(chunk)
    require("sha256:"+original.hexdigest()==LOCAL,"Los pesos de origen no coinciden con el manifiesto")
    header,after=tensors(dest)
    require(header==len(data) and len(weights)==len(after) and all(
            item["name"]==name_for(old["name"]) and all(item[k]==old[k] for k in ("size","shape","dtype"))
            for old,item in zip(weights,after,strict=True)), "Cambio de pesos al reempaquetar")
    check=hashlib.sha256()
    with dest.open("rb") as stream:
        stream.seek(header)
        while chunk:=stream.read(8*1024**2):
            check.update(chunk)
    require(check.digest()==payload.digest(),"Discrepancia en el bloque de pesos")
    receipt=dict(model=MOE,manifest=manifest,source=blob,metadata_source=URL,reference_sha256=REFERENCE,
                 header_bytes=header,header_sha256=hashlib.sha256(data).hexdigest(),
                 payload_sha256=payload.hexdigest(),bytes=dest.stat().st_size,tensors=len(weights))
    write(dest.with_suffix(".json"),receipt)
    print("Copia verificada",len(weights),"tensores")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--header",type=Path)
    args=p.parse_args()
    convert(args.dest,args.header)

"""Build the portable notebook from the adjacent modules."""
from pathlib import Path
import json
import sys


def build():
    cells=[]
    def add(source,code=False):
        entry=dict(cell_type="code" if code else "markdown",metadata={},source=source.splitlines(True))
        if code:
            entry.update(outputs=[],execution_count=None)
        cells.append(entry)
    add("""# Planlock v10 | Kaggle y Colab

**Kaggle** · Importa este cuaderno, selecciona **Settings → Accelerator → GPU T4 ×2** y pulsa **Run All**. Descarga el ZIP desde el enlace final o desde /kaggle/working. No necesitas activar Internet ni añadir datos.

**Colab** · Activa una GPU y ejecuta todas las celdas. Se intentará descargar el ZIP al terminar. Las sesiones pueden consumir cuota. Desconecta el entorno después de la prueba.

**Dos GPU y NCCL** · Compara dos políticas FSDP2 con FP32, 12 parejas por arquitectura y modelos de unos 50 millones de parámetros. Puedes cambiar a 150. Se miden colectivas en un paso separado. Los picos CUDA incluyen ambos modelos residentes.

**Una GPU con BF16 nativo** · Entrena con precisión mixta en cuatro tamaños por arquitectura, de uno en uno. Sin BF16 se omite el entrenamiento grande. Las comunicaciones de dos procesos se estiman con las formas de los parámetros. **Sin GPU** · Comprueba el código con modelos diminutos en CPU y calcula las ocho estimaciones.

Decodificadores educativos inspirados en Llama y DeepSeek. Pesos aleatorios, SGD y datos sintéticos fijos. La mezcla de expertos calcula todos los expertos y selecciona dos por token. No se descargan modelos ni se instala software. Código de Planlock bajo Apache 2.0.""")
    add("""import json, sys, tempfile, subprocess, zipfile
from pathlib import Path
import torch
import torch.distributed as dist
try:
    from IPython.display import FileLink, display
except ImportError:
    FileLink, display = str, print

MODO = "auto"  # auto, dual, individual o cpu
DUAL_M = 50  # 50 o 150
PARES = 12  # número par
TAMANOS_M = [50, 150, 500, 1000]
PASOS = 10
work=Path(tempfile.mkdtemp(prefix="planlock10-"))
src=work/"src"
src.mkdir()
ngpu=torch.cuda.device_count() if torch.cuda.is_available() else 0
nccl=dist.is_available() and dist.is_nccl_available()
print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,"NCCL",nccl)
for i in range(ngpu):
    free,total=torch.cuda.mem_get_info(i)
    print(i,torch.cuda.get_device_name(i),round(free/2**30,2),"GiB libres de",round(total/2**30,2))
mode=MODO
if mode=="auto":
    mode="dual" if ngpu>=2 and nccl else ("individual" if ngpu else "cpu")
print("Modo",mode)
if mode=="dual" and (ngpu<2 or not nccl):
    raise RuntimeError("Hacen falta dos GPU visibles y NCCL")
if mode not in ("dual","individual","cpu") or (mode=="individual" and not ngpu):
    raise ValueError("Modo incompatible")
""",True)
    add("## Módulos incluidos\nLas celdas siguientes preparan el código en una carpeta temporal privada de la sesión.")
    folder=Path(__file__).resolve().parent
    for name in ("planlock_v4","planlock_v5","planlock_v6","planlock_v7","v10_models","v10_capture","v10_report","v10_run","v10_dual"):
        f=name+".py"
        s=(folder/f).read_text(encoding="utf-8-sig")
        assert "'''" not in s
        add(f"# {f}\n(src/'{f}').write_text(r'''"+s+"''',encoding='utf8')",True)
    add("(src/'LICENSE').write_text("+repr((folder.parent/"LICENSE").read_text(encoding="utf8"))+",encoding='utf8')",True)
    add("""## Ejecutar y guardar

Se crea una carpeta nueva en cada ejecución. El ZIP incluye los informes disponibles y el registro en caso de fallo. Si una ejecución se interrumpe por completo antes de generar el ZIP, se pueden recuperar los JSON desde la carpeta que se imprime al principio mientras siga activa la sesión.""")
    add("""root=Path(tempfile.mkdtemp(prefix="Planlock-v10-",dir=Path.cwd()))
out=root/"results"
print("Directorio",root,flush=True)
if mode=="dual":
    cmd=[sys.executable,str(src/"v10_dual.py"),str(out),"--world","2","--cuda","--target",str(DUAL_M),"--pairs",str(PARES)]
else:
    cmd=[sys.executable,str(src/"v10_run.py"),str(out),"--steps",str(PASOS),"--targets",*map(str,TAMANOS_M)]
    if mode=="cpu":
        cmd.append("--cpu")
archive=root.with_suffix(".zip")
try:
    with (root/"log.txt").open("w",encoding="utf8") as log:
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    print((root/"log.txt").read_text(encoding="utf8",errors="replace")[-4500:])
    proc.check_returncode()
    if mode!="dual":
        for row in json.loads((out/"summary.json").read_text()):
            if row["status"]=="ok":
                print(row["model"],row["parameters"],round(row["median_ms"],2),"ms",round(row.get("peak_allocated_bytes",0)/2**30,3) if "peak_allocated_bytes" in row else "N/D","GiB")
finally:
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob("*"):
            if path.is_file() and path.name!="store":
                z.write(path,path.relative_to(root))
    print("ZIP",archive)
    display(FileLink(archive.name))
    if "google.colab" in sys.modules and not Path("/kaggle/working").exists():
        from google.colab import files
        files.download(str(archive))
""",True)
    add("""## Interpretación

**Dual** · paired_reduction_pct calcula la mediana de 100 × (1 − optimizado / referencia) por pareja. Si es negativa, el paso optimizado tardó más. wins cuenta parejas favorables. Los tokens por segundo usan el tiempo mediano del proceso más lento por paso. Se comparan pérdidas, pesos finales y gradientes. Los bytes de entrada no equivalen a tráfico físico.

**Individual** · Se miden 512 tokens por paso en GPU. estimated_fsdp es una proyección independiente para dos procesos FP32. El presupuesto de retención es el 50 % de los bytes de los bloques. skipped_low_free_memory indica que el margen preventivo era insuficiente. No implica que el modelo sea imposible de ejecutar. Un caso cuda_oom indica un fallo de asignación real. Los picos corresponden al asignador de PyTorch.

Antes de cerrar la sesión, descarga el ZIP. No contiene pesos ni credenciales.""")
    return dict(nbformat=4,nbformat_minor=2,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),cells=cells)


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(),ensure_ascii=False,indent=1),encoding="utf8")

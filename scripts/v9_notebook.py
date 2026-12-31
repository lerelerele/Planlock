"""Generate a standalone notebook from the adjacent source files."""
import json
from pathlib import Path
import sys


def build():
    cells=[]
    def add(text,code=False):
        cell=dict(cell_type="code" if code else "markdown",metadata={},source=text.splitlines(True))
        if code:
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add("""# Planlock v9 | Prueba de entrenamiento en Colab

Elige GPU en **Entorno de ejecución → Cambiar tipo de entorno de ejecución** y pulsa **Ejecutar todas**. El uso del entorno puede consumir unidades de Colab. Desconéctalo al terminar.

* **Una GPU** mide tiempo y memoria con SGD. No calcula una mejora distribuida.
* **Dos o más GPU y NCCL** compara dos políticas FSDP2 en las dos primeras tarjetas.
* **Sin GPU** ejecuta una comprobación en CPU. Para probar Gloo en dos procesos cambia CPU_DOBLE a True.

El código está integrado. Usa el PyTorch del entorno y datos sintéticos, sin Drive, credenciales ni descargas de pesos. Las arquitecturas son ejemplos educativos de seis capas inspirados en Llama y DeepSeek. No son versiones oficiales. El código procede del proyecto Planlock y se distribuye con licencia Apache 2.0.""")
    add("""import sys, tempfile, subprocess, json, zipfile, shutil
from pathlib import Path
import torch
import torch.distributed as dist

CPU_DOBLE = False
PARES = 12
ANCHO = 128  # 128, 256 o 512
work = Path(tempfile.mkdtemp(prefix="planlock9-"))
src = work / "src"
src.mkdir()
out = work / "resultados"
count = torch.cuda.device_count() if torch.cuda.is_available() else 0
nccl = dist.is_available() and dist.is_nccl_available()
world = 2 if (count >= 2 and nccl) or (not count and CPU_DOBLE) else 1
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "NCCL", nccl)
for i in range(count):
    free, total = torch.cuda.mem_get_info(i)
    print(i,torch.cuda.get_device_name(i),round(free/2**30,2),"GiB libres de",round(total/2**30,2))
print("Procesos",world,"Dispositivo","GPU" if count else "CPU")
if world == 1:
    print("Solo entrenamiento individual. No se estimará ahorro entre GPU.")
""",True)
    add("""## Código integrado

Las siguientes celdas escriben los módulos en una carpeta temporal de esta sesión. El optimizador selecciona las capas que caben en un presupuesto adicional del 50 % del tamaño de los bloques. La raíz permanece completa después del forward en las dos variantes.""")
    folder=Path(__file__).resolve().parent
    for name in ("planlock_v4","planlock_v5","planlock_v6","planlock_v7","v9_capture","v9_models","v9_report","v9_run"):
        file=name+".py"
        source=(folder/file).read_text(encoding="utf-8-sig")
        assert "'''" not in source
        add(f"# {file}\n(src / '{file}').write_text(r'''"+source+"''',encoding='utf8')",True)
    add("(src / 'LICENSE').write_text("+repr((folder.parent/"LICENSE").read_text(encoding="utf8"))+",encoding='utf8')",True)
    add("""## Entrenar y descargar

Cada variante usa ejemplos fijos de 64 tokens, lote local de dos y precisión FP32. La descarga incluye mediciones y diagnóstico, también si el proceso falla. Si el navegador bloquea la descarga, busca el ZIP en Archivos. En caso de incompatibilidad de FSDP2, revisa el registro antes de interpretar el resultado.""")
    add("""out = Path(tempfile.mkdtemp(prefix="run-",dir=work)) / "resultados"
cmd = [sys.executable,str(src/"v9_run.py"),str(out),"--world",str(world),"--pairs",str(PARES),"--width",str(ANCHO)]
if count:
    cmd.append("--cuda")
log=out.parent/"registro.txt"
try:
    with log.open("w",encoding="utf8") as f:
        proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=900)
    print(log.read_text(encoding="utf8",errors="replace")[-5000:])
    proc.check_returncode()
finally:
    archive=Path.cwd()/("Planlock-v9-"+out.parent.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in out.parent.rglob("*"):
            if path.is_file() and path.name!="store":
                z.write(path,path.relative_to(out.parent))
    print("Resultados",archive)
    if "google.colab" in sys.modules or Path("/content").is_dir():
        from google.colab import files
        files.download(str(archive))
""",True)
    add("""## Cómo leer el informe

En summary.json, **paired_reduction_pct** es la mediana de 100 × (1 − optimizado / referencia) por pareja. Valores negativos indican que tardó más. Cada paso usa el tiempo del proceso más lento. **wins** cuenta las parejas favorables. Los bytes de entrada de las colectivas no son tráfico físico. Los picos CUDA reflejan la memoria asignada por PyTorch con ambos modelos residentes en la comparación. No equivalen a medir cada modelo aislado.

Con una GPU solo aparecen tiempos y memoria individuales. Para comprobar NCCL necesitas dos dispositivos visibles en una misma sesión. El informe de CPU local no predice la ganancia en GPU.""")
    return dict(nbformat=4,nbformat_minor=2,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),cells=cells)


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(),ensure_ascii=False,indent=1),encoding="utf8")

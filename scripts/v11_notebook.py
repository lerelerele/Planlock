"""Generate a standalone dual-GPU experiment without any uploads or installations."""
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
    add("""# Planlock v11 · Comparación con retención manual
Para Kaggle, activa T4 ×2 y ejecuta todas las celdas. La sesión consume cuota. Se requieren dos GPU y NCCL. El cuaderno no descarga pesos ni instala software. Código de Planlock bajo Apache 2.0.

Se prueban dos decodificadores educativos con datos sintéticos en FP32, 500 y 1 000 millones de parámetros. La referencia base redistribuye los bloques después del forward. La manual conserva por orden los bloques que quepan en el 50 % de sus bytes. Planlock maximiza los bytes de entrada evitados bajo ese mismo límite. En todos los casos se conserva la raíz. Cada referencia se compara por separado con Planlock en 12 pares con orden alterno.

El ZIP se actualiza al terminar cada bloque. Descarga el último enlace al completar los cuatro bloques y detén la sesión. Puedes usar v11_audit.py con el ZIP de resultados para comprobar los registros.""")
    add("""from pathlib import Path
import tempfile,subprocess,sys,zipfile,json,torch
from IPython.display import FileLink,display
assert torch.cuda.device_count()>=2 and torch.distributed.is_nccl_available()
for i in range(2):
    print(i,torch.cuda.get_device_name(i),torch.cuda.mem_get_info(i))
src=Path(tempfile.mkdtemp(prefix="pl11src-"))""",True)
    folder=Path(__file__).resolve().parent
    for name in ("planlock_v4","planlock_v5","planlock_v6","planlock_v7","v10_models","v10_capture","v10_run","v11_report","v11_dual"):
        f=name+".py"
        s=(folder/f).read_text(encoding="utf-8-sig")
        assert "'''" not in s
        add(f"# {f}\n(src/'{f}').write_text(r'''"+s+"''',encoding='utf8')",True)
    add("(src/'LICENSE').write_text("+repr((folder.parent/"LICENSE").read_text(encoding="utf8"))+",encoding='utf8')",True)
    add("""root=Path(tempfile.mkdtemp(prefix="Planlock-v11-",dir=Path.cwd()))
print(root,flush=True)
for target in (500,1000):
    for manual in (False,True):
        name=str(target)+("-manual" if manual else "-base")
        print(name,flush=True)
        cmd=[sys.executable,str(src/"v11_dual.py"),str(root/name),"--world","2","--cuda","--target",str(target),"--pairs","12"]+(["--manual"] if manual else [])
        with (root/(name+".txt")).open("w") as log:
            rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT)
        print((root/(name+".txt")).read_text()[-2400:],flush=True)
        archive=root.with_suffix(".zip")
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for f in root.rglob("*"):
                if f.is_file() and f.name!="store":
                    z.write(f,f.relative_to(root))
        display(FileLink(archive.name))
        if rc:
            raise RuntimeError(name)
""",True)
    add("""## Interpretación
En los bloques manual, base_median_ms corresponde a la regla manual. paired_reduction_pct es la mediana de 100 × (1 − tiempo Planlock / tiempo de referencia) en cada pareja. Un signo negativo favorece a la referencia. Los tiempos se toman del proceso más lento en cada paso. Los picos de PyTorch incluyen las dos variantes residentes. La reducción en bytes de entrada de las colectivas no mide el tráfico físico. No se comparan directamente los tiempos absolutos de procesos distintos.""")
    return dict(nbformat=4,nbformat_minor=2,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),cells=cells)


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(),ensure_ascii=False,indent=1),encoding="utf8")

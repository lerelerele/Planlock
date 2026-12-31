"""Build the single-file Kaggle runner from these scripts and the E0.12 worker."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCES={
    "E013":"matrix.py run13.py report13.py test_matrix.py",
    "E012":"bench.py fixture.py training.py audit_memory.py planlock_memory.py v10_models.py planlock_v4.py planlock_v5.py planlock_v6.py planlock_v7.py LICENSE",
}
INTRO="""# Planlock E0.13 · ¿Cuánto hay que recalcular?

Activa **dos GPU T4** en Kaggle y ejecuta todas las celdas. No se descargan modelos. Al finalizar, pulsa el enlace al ZIP o búscalo en **Output**. Si una ejecución falla, conserva el ZIP con el registro del error.

Se usa la misma carga de E0.12 con 28.342.016 parámetros en FP32, 10 bloques, entradas sintéticas, dos secuencias de 64 tokens por proceso, FSDP2, TP y AdamW. Cada dispositivo calcula los cuatro expertos y pondera dos. No se prueba reparto de expertos ni inferencia.

| Configuración | Capas que conserva completas | Capas que recalcula |
|---|---|---|
| Control | Ninguna | Ninguna |
| Manual inicial | 1 a 5 | Ninguna |
| Manual final | 5 a 9 | Ninguna |
| Solo recálculo | Ninguna | 0 a 6 |
| Compacta | 5 a 9 | 0 a 6 |
| Ligera | 8 y 9 | Ninguna |
| PyTorch manual equivalente | 5 a 9 | 0 a 6 |

La última fila repite la configuración compacta, escrita a mano. Mide la variación entre dos ejecuciones equivalentes. El tiempo para generar las propuestas se mide aparte. El barrido completo añade seis opciones intermedias de recálculo y una con bloques de tamaños distintos. El control y los modelos se ejecutan por separado.
"""
GUIDE="""## Cómo interpretar la prueba

Se ejecutan dos rondas en orden aleatorio e inverso con datos distintos entre rondas. Cada configuración usa procesos nuevos, ocho pasos de calentamiento, una captura y doce pasos de medición. Se toma el tiempo del proceso más lento. Se comprueba la igualdad con el control de todas las salidas y de los pesos, gradientes y momentos en tres puntos.

Una opción excede el presupuesto si en cualquiera de las GPU y rondas supera el máximo asignado del control en el arranque, el pico asignado en los pasos medidos o el incremento por paso. Se informa también de la reserva de PyTorch. El ensayo puede superar el presupuesto mientras explora opciones. No se recomienda una política para producción con estas dos rondas.

**BARRIDO_COMPLETO** viene activado para buscar el menor recálculo entre cero y siete bloques. Si lo desactivas se ejecutan solo las siete configuraciones de la tabla y la conclusión será parcial.
"""
START="""import json, os, sys, tempfile, subprocess, zipfile
from pathlib import Path
from IPython.display import FileLink, display
BARRIDO_COMPLETO = True
sources = """
RUN="""work=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
root=Path(tempfile.mkdtemp(prefix='Planlock-E013-',dir=work))
for path,src in sources.items():
    f=root/path
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(src,encoding='utf8')
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
         TORCH_COMPILE_DISABLE='1',PYTHONUNBUFFERED='1')
log=root/'registro.txt'
def launch(args):
    with log.open('a', encoding='utf8') as stream:
        with subprocess.Popen([sys.executable,*args], cwd=root/'E013',env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if line.strip().startswith(('Ronda','Pico adicional','E0.13','Bloques mínimos','Coste mediano','La confirmación')) or ' FSDP | ' in line:
                    print(line.rstrip(),flush=True)
            status=proc.wait()
    if status:
        print(log.read_text(encoding='utf8')[-2500:])
        raise RuntimeError('Ejecución incompleta. Revisa el registro del ZIP.')
try:
    launch(['-m','unittest','test_matrix'])
    print('Iniciando',28 if BARRIDO_COMPLETO else 14,'ejecuciones de dos procesos.',flush=True)
    launch(['run13.py','../run']+(['--sweep'] if BARRIDO_COMPLETO else []))
    report=json.loads((root/'run'/'summary.json').read_text())
    if not report['gpu'] or report['rounds']!=2:
        raise RuntimeError('Falta la ejecución CUDA completa')
    print('Dos rondas verificadas. La siguiente decisión requiere confirmar en otras sesiones.')
finally:
    out=root.with_suffix('.zip')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file() and (f.suffix in ('.json','.py','.txt') or f.name=='LICENSE'):
                z.write(f,f.relative_to(root))
    print('Archivo',out)
    display(FileLink(os.path.relpath(out)))
"""


def cell(kind,tag,text):
    return dict(cell_type=kind,id=tag,metadata={},source=text.splitlines(True),
                **(dict(execution_count=None,outputs=[]) if kind=="code" else {}))


def build():
    files={f"{folder}/{name}":(HERE.parent/folder/name).read_text(encoding="utf-8-sig")
           for folder,names in SOURCES.items() for name in names.split()}
    for name,s in files.items():
        if name.endswith(".py"):compile(s,name,"exec")
    cells=[cell("markdown","matrix",INTRO),cell("markdown","guide",GUIDE),
           cell("code","source",START+repr(files)+"\n"),cell("code","run",RUN)]
    for c in cells:
        if c["cell_type"]=="code":compile(''.join(c["source"]),c["id"],"exec")
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name="python3",
                language="python",display_name="Python 3")),cells=cells)


if __name__=="__main__":
    import sys
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"Planlock-E013-Kaggle.ipynb"
    dest.write_text(json.dumps(build(),ensure_ascii=False,indent=1),encoding='utf-8')

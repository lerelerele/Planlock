from pathlib import Path
import json
names=['fixture.py','training.py','v10_models.py','planlock_v4.py','planlock_v5.py','planlock_v6.py',
       'planlock_v7.py','planlock_memory.py','audit_memory.py','apply_selected.py','bench.py','test_memory.py','LICENSE']
files={n:Path(n).read_text(encoding="utf-8-sig") for n in names}
def cell(kind,tag,text):
    return dict(cell_type=kind,id=tag,metadata={},source=text.splitlines(True),
                **(dict(execution_count=None,outputs=[]) if kind=='code' else {}))

intro="""# Planlock E0.12 · Memoria en dos GPU

Activa **dos T4** en Kaggle y ejecuta todas las celdas. Se usa PyTorch con NCCL. El cuaderno incluye el código y funciona sin descargar pesos. Al terminar, descarga el ZIP desde el enlace o desde **Output**. Si falla una prueba, el ZIP conserva el registro.

El ensayo usa el modelo sintético de E0.11, con 28.342.016 parámetros en FP32, diez bloques, dos secuencias de 64 tokens por GPU, AdamW, vocabulario partido entre GPU y FSDP2 en los bloques. Cada GPU calcula los cuatro expertos y pondera dos por token.

| Variante | Capas que conserva completas | Capas que recalcula en la retropropagación | Llamadas FSDP previstas |
|---|---|---|---|
| Control | Ninguna de las diez | Ninguna | 32 |
| Compacta | 5 a 9 | 0 a 6 | 27 |
| Ligera | 8 y 9 | Ninguna | 30 |

Las capas se numeran desde cero. El ensayo evita cargar dos modelos a la vez en una GPU. Cada configuración arranca en procesos nuevos. Las dos rondas invierten el orden y cambian los datos, con las mismas entradas y pesos iniciales para todas las variantes de cada ronda.
"""
limits="""## Cómo se decide

Cada ronda incluye ocho pasos de calentamiento, uno con captura de comunicaciones y doce pasos de medición. Se comparan las salidas de todos los pasos y las huellas de pesos, gradientes y momentos de AdamW en tres puntos. Un desacuerdo invalida la ejecución.

La política elegida debe igualar o reducir los tres máximos del control en **cada GPU y cada ronda**. Se comprueban la memoria asignada al arrancar, el pico absoluto en los pasos medidos y el incremento por paso. Se informa por separado de la reserva del asignador de PyTorch. El contexto CUDA y las asignaciones externas a PyTorch pueden ocupar más memoria.

Si ambas opciones cumplen, se elige la que más comunicación evita. Si ninguna cumple, se conserva el control. La calibración puede superar el pico de referencia mientras prueba opciones. El resultado solo se aplica a esta carga. Recalcular activaciones puede aumentar el tiempo. Los tiempos se incluyen como diagnóstico.
"""
payload="""from pathlib import Path
import os, json, zipfile, subprocess, sys, tempfile
from IPython.display import display, FileLink
work=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
sources="""+repr(files)+"""
print('Código preparado. Ejecuta la última celda para iniciar la prueba.')
"""
runner="""root=Path(tempfile.mkdtemp(prefix='Planlock-E012-',dir=work))
for name,source in sources.items():
    (root/name).write_text(source,encoding='utf-8')
log=root/'registro.txt'
env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def launch(args):
    with log.open('a',encoding='utf8') as f:
        with subprocess.Popen([sys.executable,'-u',*args],cwd=root,env=env,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
            for line in p.stdout:
                f.write(line)
                f.flush()
                if line.strip().startswith(('Ronda','Pico adicional','Rank ')):
                    print(line.rstrip(),flush=True)
            status=p.wait()
    if status:
        print(log.read_text(encoding='utf8')[-2500:])
        raise RuntimeError('La prueba no terminó. Conserva el ZIP para revisar el registro.')
try:
    launch(['-m','unittest','test_memory.Guard'])
    launch(['bench.py','run'])
    launch(['apply_selected.py','run'])
    report=json.loads((root/'run'/'summary.json').read_text())
    assert report['metric']=='CUDA_ALLOCATED'
    labels={'base':'Control','compact':'Compacta','light':'Ligera'}
    def mb(x): return f'{x/1048576:.2f}'
    print('Configuración verificada y reaplicada →',labels[report['selected']])
    for key in ('base','compact','light'):
        r=report['results'][key]
        def peak(field): return mb(max(p[field] for p in r['peaks']))
        print(labels[key], '·',r['fsdp_calls'],'llamadas FSDP ·',round(r['median_ms'],2),'ms por paso')
        print('  Pico adicional',mb(r['max_increment']),'MiB · absoluto',peak('peak_allocated'),
              'MiB · arranque',peak('startup_allocated'),'MiB · reserva',peak('peak_reserved'),'MiB')
        if r['overruns']: print('  Descartada por exceso de memoria',r['overruns'])
    (root/'reaplicado.json').write_text(json.dumps({'selected':report['selected'],'verified':True}))
finally:
    out=root.with_suffix('.zip')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file() and (f.name in sources or f.suffix in ('.json','.txt')):
                z.write(f,f.relative_to(root))
    print('Archivo guardado en',out)
    display(FileLink(os.path.relpath(out)))
"""
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name="python3",language="python",display_name="Python 3")),
        cells=[cell("markdown","intro",intro),cell("code","source",payload),cell("markdown","selection",limits),cell("code","run",runner)])
for c in nb["cells"]:
    if c["cell_type"]=="code":compile(''.join(c["source"]),c["id"],"exec")
Path('Planlock-E012-Kaggle.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')


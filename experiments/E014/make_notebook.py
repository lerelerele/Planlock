"""Generate a self-contained Kaggle notebook. No third-party build dependency."""
import base64
import json
from pathlib import Path
import sys
import zlib
from protocol import HERE, SOURCES


INTRO = """# Planlock E0.14 · Elegir una configuración de entrenamiento

En Kaggle selecciona **GPU T4 ×2** y pulsa **Run All**. No hace falta activar Internet ni instalar paquetes. Al terminar, descarga el ZIP del enlace o desde **Output**. Si la ejecución falla, el ZIP incluye el registro del error.

El ensayo compara 10 configuraciones con el mismo modelo sintético de 28.342.016 parámetros en FP32, 10 bloques, FSDP2, TP y AdamW. Por proceso se usan dos secuencias de 64 tokens. Los expertos se calculan localmente. El resultado solo es aplicable a esta carga.

| Objetivo | Cómo se elige |
|---|---|
| Tiempo | Menor mediana de tiempo por paso del proceso más lento |
| Memoria | Menor pico asignado, incluido el arranque. En caso de empate, menor reserva y después menor tiempo |
| Comunicación | Más bytes de entrada evitados en FSDP por proceso. En caso de empate, menor tiempo |

Una opción queda fuera si supera el pico asignado al arrancar, el pico asignado durante los pasos o el incremento del control en una GPU y ronda. Los límites opcionales de abajo se añaden a esta regla. **Restringen la elección después de medir. La calibración puede superar esos límites.** La reserva pertenece al asignador de PyTorch y no equivale a toda la memoria de la tarjeta.
"""

OPTIONS = """# Valores opcionales. Usa None para no imponer un límite adicional.
ASIGNADA_MIB = None
RESERVADA_MIB = None
TIEMPO_EXTRA_PCT = None
# True fuerza una calibración nueva y conserva la anterior.
RECALIBRAR = False
"""

EXPLAIN = """## Calibración y comprobaciones

Cada opción arranca en dos procesos nuevos. Hay dos rondas con lotes distintos y orden inverso. En cada una se hacen cinco pasos de calentamiento, una captura y seis pasos medidos. Se verifican las salidas, el inventario de comunicaciones y las huellas de pesos, gradientes y momentos de AdamW. Se compara cada opción con la mejor regla manual viable para el mismo objetivo.

La primera ejecución también vuelve a probar una alternativa viable con otros lotes, si es posible. Esta comprobación funcional no cuenta como confirmación. Si una candidata supera el umbral del 5 % en velocidad o memoria, se guarda la comparación propuesta para cinco sesiones posteriores.

Para cambiar los límites en la misma sesión, modifica la primera celda y vuelve a ejecutar todas las celdas con **RECALIBRAR = False**. Se validan el equipo, el código, la carga y los registros guardados antes de reutilizarlos. El código incluido se descomprime en una carpeta nueva y se conserva en el ZIP.
"""

SOURCE = """import base64, json, os, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path
from IPython.display import FileLink, display
# Los scripts completos también quedan disponibles como archivos en el ZIP.
sources = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
"""

RUN = """from uuid import uuid4

work = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
old = globals().get('planlock_e014_folder')
reuse = bool(old and not RECALIBRAR and (old/'run'/'complete.json').is_file())
root = old if reuse else Path(tempfile.mkdtemp(prefix='Planlock-E014-', dir=work))
planlock_e014_folder = root
tag = uuid4().hex[:8]
out = work / (root.name + ('-' + tag if reuse else '') + '.zip')
log = root / 'registro.txt'
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
           TORCH_COMPILE_DISABLE='1', PYTHONUNBUFFERED='1', PYTHONUTF8='1')

def launch(args):
    with log.open('a', encoding='utf8') as stream:
        with subprocess.Popen([sys.executable, *args], cwd=root/'E014', env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace') as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if line.strip().startswith(('Ronda', 'Calibración', 'Planlock', 'Tiempo', 'Memoria', 'Comunicación',
                    'Esta exploración', 'Ninguna', 'Se conserva', 'Control fuera', 'Pendiente', 'Pares verificados',
                    'Verificación funcional', 'Ran ', 'OK')) or ' FSDP | ' in line or 'incremento ' in line:
                    print(line.rstrip(), flush=True)
            status = proc.wait()
    if status:
        print(log.read_text(encoding='utf8')[-2500:])
        raise RuntimeError('Ejecución incompleta. Revisa el registro del ZIP.')

try:
    if reuse and (root/'smoke.json').is_file() and not (root/'smoke'/'session.json').is_file():
        raise RuntimeError('La comprobación anterior falló. Revisa el registro y activa RECALIBRAR.')
    for path, src in sources.items():
        f = root / path
        if reuse:
            if not f.is_file() or f.read_text(encoding='utf8') != src:
                raise RuntimeError('Los scripts han cambiado. Activa RECALIBRAR.')
        else:
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_text(src, encoding='utf8')
    args = []
    for option, value in [('--allocated-mib', ASIGNADA_MIB), ('--reserved-mib', RESERVADA_MIB),
                          ('--slowdown-pct', TIEMPO_EXTRA_PCT)]:
        if value is not None:
            args.extend([option, str(value)])
    launch(['-m', 'unittest', 'test_tune', 'test_matrix'])
    print('Validando la calibración guardada.' if reuse else 'Iniciando dos rondas de diez configuraciones.')
    launch(['calibrate.py', '../run'])
    saved = json.loads((root/'run'/'complete.json').read_text(encoding='utf8'))
    if not saved['report']['gpu'] or saved['report']['rounds'] != 2:
        raise RuntimeError('Faltan las dos rondas completas en CUDA.')
    print('Tiempo de calibración', round(saved['seconds'], 1), 's')
    decision = 'decision-' + tag + '.json'
    launch(['tune.py', '../run', *args, '--out', '../' + decision])
    data = json.loads((root/decision).read_text(encoding='utf8'))
    for goal, result in data['goals'].items():
        if result['proposal']:
            launch(['confirm.py', 'freeze', '../run', '../' + goal + '-' + tag + '.json', '--goal', goal, *args])
    if not reuse and 'base' in data['eligible']:
        check = next((g for g in ('communication', 'memory', 'speed')
                      if data['goals'][g]['best_observed'] not in (None, 'base')), None)
        if check:
            print('Comprobando con nuevos lotes', data['goals'][check]['best_observed'])
            launch(['confirm.py', 'freeze', '../run', '../smoke.json', '--goal', check, '--smoke', *args])
            launch(['confirm.py', 'session', '../run', '../smoke.json', '1', '../smoke'])
    if (root/'smoke'/'session.json').is_file():
        smoke = json.loads((root/'smoke'/'session.json').read_text(encoding='utf8'))
        if smoke['violations']:
            print('La alternativa incumplió los límites al repetir. Mantén el control si es viable.')
    print('Decisión guardada en', decision)
finally:
    with zipfile.ZipFile(out, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file() and (f.suffix in ('.json', '.py', '.txt', '.md') or f.name == 'LICENSE'):
                z.write(f, f.relative_to(root))
    print('Archivo', out)
    display(FileLink(os.path.relpath(out)))
"""


def cell(kind, tag, body):
    metadata = {"jupyter": {"source_hidden": True}} if tag == "sources" else {}
    return dict(cell_type=kind, id=tag, metadata=metadata, source=body.splitlines(True),
                **(dict(execution_count=None, outputs=[]) if kind=="code" else {}))


def build():
    files = dict(SOURCES)
    files["E012"] += " LICENSE"
    files["E013"] += " test_matrix.py"
    files["E014"] += " audit14.py tune.py confirm.py test_tune.py README.md"
    scripts = {folder+"/"+name: (HERE.parent/folder/name).read_text(encoding="utf-8-sig")
               for folder, names in files.items() for name in names.split()}
    for name, text in scripts.items():
        if name.endswith(".py"):
            compile(text, name, "exec")
    payload = base64.b64encode(zlib.compress(json.dumps(scripts, ensure_ascii=False).encode(), 9)).decode()
    source = SOURCE.replace("PAYLOAD", repr(payload))
    cells = [cell("markdown", "intro", INTRO), cell("code", "options", OPTIONS),
             cell("markdown", "checks", EXPLAIN), cell("code", "sources", source), cell("code", "run", RUN)]
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), c["id"], "exec")
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"Planlock-E014-Kaggle.ipynb"
    path.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf-8")

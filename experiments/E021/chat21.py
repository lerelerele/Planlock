"""Opt-in local chat experiment. Does not change the default Planlock launcher."""
from pathlib import Path
import argparse
import tempfile
from audit21 import verify, verify_repeat
from run21 import (PROFILE, PROFILES, Monitor, validate_engine, reference, runtime, identify,
                   options, serve, check_flags, check_cache, observe, resources, require,
                   fits_again, probe, budget, identity, safe)
from asistente20 import choose
from lanzar import answer


def chat_only(decision,retest):
    # A passing chat group permits a separate, explicitly experimental session.
    # It never changes the general selection or enables the completion endpoint in the UI.
    group=decision["groups"]["check"]
    require(group["passed"] and group["primary"]["matched"] and group["whole"]["matched"]
            and decision["groups"]["cal"]["whole"]["matched"]
            and retest["repeat"]["matched"],"Falta una comparación válida para chat")
    return group["primary"]


def preflight(root):
    original=root/"E019"
    result=root/"E021"
    ref=original/"120b"/"selection.json"
    engine=result/"engine"
    summary=chat_only(verify(ref,result),verify_repeat(ref,result))
    require(choose(original,"chat")[:2]==(PROFILE,PROFILE),"Falta validar la reutilización de E0.20")
    stock,path,report,initial,minimum=reference(original)
    validate_engine(stock.parent,engine,"plan")
    exe=engine/"llama-server.exe"
    require(runtime(exe,identify(original/"120b")[1])==report["runtime"],"Motor incompatible")
    state=probe()
    require(identity(state[0])==report["hardware"] and fits_again(PROFILE,budget(state),initial,minimum),
            "La GPU está ocupada o no hay margen de memoria para el perfil intermedio")
    return exe,path,summary


def interactive(root,question=None):
    exe,path,summary=preflight(root)
    print("Planlock E0.21 · Chat experimental de GPT-OSS 120B")
    print(f"Cuatro preguntas verificadas · {summary['disk_pct']:.1f} % menos expertos leídos al generar.")
    print("El resultado varía según la tarea. Para el uso habitual sigue disponible E0.20.")
    print("Cargando el modelo local. Presupuesto de caché de expertos de 10 GiB en GPU y 12 GiB en RAM.",
          flush=True)
    monitor=Monitor()
    with tempfile.TemporaryDirectory() as tmp, options("plan",False):
        log=Path(tmp)/"chat.log"
        with serve(exe,path,PROFILES[PROFILE],log,monitor=monitor,startup_timeout=360) as (url,load):
            check_flags(log,"plan",False)
            check_cache(PROFILE,observe(log))
            require(safe(resources()) and not monitor.reason,"Sin margen tras la carga")
            print(f"Listo en {load/1000:.1f} s · Política 7 activa · Sin trazas por token.")
            print("Las preguntas son independientes. Pulsa Intro en blanco para cerrar.",flush=True)
            while True:
                try:
                    text=(question if question is not None else input("\nPregunta > ")).strip()
                except EOFError:
                    break
                if not text:
                    break
                require(safe(resources()) and not monitor.reason,"Sin margen para la consulta")
                answer(url,text,timed=True,reuse_prefix=True)
                if question is not None:
                    break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--pregunta")
    args=p.parse_args()
    try:
        interactive(args.data.resolve(),args.pregunta)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError) as err:
        p.exit(1,f"Se detiene E0.21. {err}. Puedes abrir Iniciar-Planlock.cmd y elegir 4.\n")
    except KeyboardInterrupt:
        print("\nSesión cerrada.")

"""Choose a measured E0.20 policy. If the calibration is unavailable, preserve E0.19."""
import argparse
from pathlib import Path
from audit20 import audit
from run20 import PROFILE, read, require
from lanzar import launch


def choose(root, goal, folder=None):
    if goal=="anterior":
        return None,None,"Se conserva la selección de E0.19, sin reutilizar entradas."
    if goal=="ram":
        return "ligero",None,"Se prioriza dejar memoria libre para otras aplicaciones."
    require(goal=="chat","Objetivo desconocido")
    try:
        folder=folder or root.parent/"E020"
        ref=read(root/"120b"/"selection.json")
        result=audit(folder,ref)
        require(result==read(folder/"decision.json") and result["enable_reuse"],
                "Sin mejora validada para este perfil")
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        return None,None,"Falta una calibración válida de E0.20. Se usará E0.19."
    hold=result["groups"]["check"]
    pct=hold["read_bytes"]["paired_pct"]
    return PROFILE,PROFILE,(f"Chat local · reducción mediana de lecturas del {pct:.1f} % "
                            "en tres consultas de comprobación tras la primera.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,help="Carpeta de datos de E019")
    parser.add_argument("--modo",choices=["chat","ram","anterior"],default="chat")
    parser.add_argument("--resultados",type=Path,help="Carpeta opcional de otra calibración E020")
    parser.add_argument("--pregunta")
    args=parser.parse_args()
    root=args.root.resolve()
    preferred,reuse,note=choose(root,args.modo,args.resultados)
    print(note,flush=True)
    try:
        launch(root,args.pregunta,"gpt120",preferred=preferred,reuse_on=reuse)
    except (OSError,RuntimeError,ValueError) as err:
        parser.exit(1,f"Planlock · {err}\n")


if __name__=="__main__":
    main()

"""Static probes on in-memory copies of the pinned TorchTitan dispatcher."""
import ast, copy, json, subprocess, sys
from pathlib import Path
import e0_reference_extractor as e
from e0_mutations import FUN, REL, PE
from dataclasses import replace

def measure(tree):
    source=ast.unparse(tree)
    compile(source, REL, 'exec')
    visitor=e.InventoryVisitor(PE, REL, source)
    visitor.visit(ast.parse(source))
    rows=[replace(r,route_status="ACTIVE_STATIC") for r in visitor.candidates
          if r.enclosing_function in FUN and r.kind=="explicit_communication"]
    return dict(calls=len(rows),unclassified=sum(r.transition is None for r in rows),
                logical=e.transition_inventory(rows)[PE])

def probe(root, measure=measure):
    sha=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if sha!=e.REFERENCE_SHA:
        raise ValueError(sha)
    source=subprocess.check_output(['git','-C',str(root),'show',sha+':'+REL]).decode()
    base=ast.parse(source)
    result={'sha':sha,'baseline':measure(base),'cases':[]}
    for name in FUN:
        for mode in ('duplicate','change_group','add_all_reduce','remove_both_paths'):
            tree=copy.deepcopy(base)
            fn,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
            branch,=[n for n in fn.body if isinstance(n,ast.If) and
                     any(isinstance(v,ast.Return) for v in n.body)]
            ret,=[n for n in branch.body if isinstance(n,ast.Return)]
            call=ret.value
            assert ast.unparse(call.func)=='all_to_all_single'
            if mode=='duplicate':
                branch.body.insert(0,ast.Expr(copy.deepcopy(call)))
            elif mode=='change_group':
                args=[k for k in call.keywords if k.arg=='group']
                if args:
                    args[0].value=ast.parse('self.other_mesh',mode='eval').body
                else:
                    call.args[-1]=ast.parse('self.other_mesh',mode='eval').body
            elif mode=='add_all_reduce':
                tree.body.insert(next(i for i,s in enumerate(tree.body) if isinstance(s,ast.ImportFrom)
                                      and s.module=='torch.distributed._functional_collectives'),
                                 ast.parse('from torch.distributed._functional_collectives import all_reduce').body[0])
                branch.body.insert(0, ast.Expr(ast.Call(ast.Name('all_reduce',ast.Load()),
                    [copy.deepcopy(call.args[0]),ast.Constant('sum'),ast.parse('self.ep_mesh',mode='eval').body],[])))
            else:
                fn.body=[ast.Return(copy.deepcopy(call.args[0]))]
            observed=measure(ast.fix_missing_locations(tree))
            result['cases'].append(dict(fn=name,mutation=mode,**observed,
                logical_changed=observed['logical']!=result['baseline']['logical']))
    return result

if __name__=='__main__':
    print(json.dumps(probe(Path(sys.argv[1])),indent=2))

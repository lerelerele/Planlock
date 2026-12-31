"""Planlock E0 stress test. Python 3.12. Executes only generated toy functions with recording stubs."""
import argparse, csv, json, random, sys
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from dataclasses import replace
import ast
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e0_reference_extractor as e

SEED=20260815
FUN=('_dispatch_token_exchange','_combine_token_exchange','_token_count_exchange')
EQ=('comment','import_alias','rename_local','temp_result','helper','rename_function',
    'keyword_group','format','module_alias','dynamic_literal')
CH=('add_all_reduce','remove','duplicate','group','split','replace_op','swap_order',
    'add_broadcast','repeat_loop','add_reduce_scatter')
MOD='torch.distributed._functional_collectives'
OPS=('all_to_all_single','all_reduce','broadcast','reduce_scatter_tensor')
PE='PE_moe'
REL='torchtitan/models/common/token_dispatcher.py'

def plans():
    rng=random.Random(SEED)
    unique=set()
    for i in range(5000):
        while True:
            size=rng.choice((2,4,8))
            groups=rng.sample(range(8),3)
            splits=tuple(tuple(rng.randint(1,12) for _ in range(size)) for _ in FUN)
            key=(tuple(groups),splits)
            if key not in unique:
                unique.add(key)
                break
        yield i, groups,splits,rng.randrange(3),EQ[i%10],CH[(i//10)%10]

def render(groups,splits,k,eq='',ch=''):
    names=list(FUN)
    lines=[f'from {MOD} import '+', '.join(OPS)]
    symbol=OPS[0]
    if eq=='import_alias':
        lines[0]=lines[0].replace(symbol,symbol+' as exchange')
        symbol='exchange'
    if eq=='comment':
        lines.insert(0,'# reformatted')
    if eq=='module_alias':
        lines.append('import '+MOD+' as fc')
        symbol='fc.'+symbol
    if eq=='dynamic_literal':
        lines.append('import importlib')
        symbol='importlib.import_module("'+MOD+'").'+symbol
    for j in range(3):
        if j==k and eq=='rename_function':
            names[j]='renamed_exchange'
        x='payload' if eq=='rename_local' else 'x'
        g=groups[j]
        parts=list(splits[j])
        mode=ch if j==k else ''
        if mode=='group':
            g=(g+1)%8
        if mode=='split':
            parts[0]+=1
        group=f"'mesh{g}'"
        arg=('group=' if eq=='keyword_group' else '')+group
        call=f'{symbol}({x}, {parts}, {parts}, {arg})'
        if mode=='replace_op':
            call=f"all_reduce({x}, 'sum', {group})"
        if mode=='remove':
            call=x
        body=[]
        if mode=='duplicate':
            body.append(f'{x} = {call}')
        if mode=='repeat_loop':
            body += ['for _ in range(2):', '    '+x+' = '+call]
            call=x
        if mode=='add_all_reduce':
            body.append(f"{x} = all_reduce({x}, 'sum', {group})")
        if mode=='add_broadcast':
            body.append(f'{x} = broadcast({x}, 0, {group})')
        if mode=='add_reduce_scatter':
            body.append(f"{x} = reduce_scatter_tensor({x}, 'sum', 0, {group})")
        if eq=='temp_result':
            body.extend(['answer = '+call,'return answer'])
        else:
            body.append('return '+call)
        fn=names[j]
        if eq=='helper' and j==k:
            lines += [f'def {fn}({x}):',f'    return helper({x})']
            fn='helper'
        lines += [f'def {fn}({x}):']+['    '+line for line in body]
    if ch=='swap_order':
        other=(k+1)%3
        names[k],names[other]=names[other],names[k]
    lines+=['def step(x):']+['    x = '+fn+'(x)' for fn in names]+['    return x']
    code='\n'.join(lines)+'\n'
    return ast.unparse(ast.parse(code)) if eq=='format' else code

def oracle(code):
    trace=[]
    def record(op):
        def fn(x,*args,**kwargs):
            trace.append((op, *args, *kwargs.values()))
            return x
        return fn
    module=SimpleNamespace(**{op:record(op) for op in OPS})
    def loader(name,*_):
        if name=='importlib':
            return SimpleNamespace(import_module=loader)
        if name!=MOD:
            raise ValueError(name)
        return SimpleNamespace(distributed=SimpleNamespace(_functional_collectives=module),
                               **vars(module))
    scope={'__builtins__':{'__import__':loader,'range':range}}
    exec(compile(code,'<generated>','exec'),scope)
    scope['step'](None)
    return trace

def inspect_source(code):
    tree=ast.parse(code)
    visitor=e.InventoryVisitor(PE,REL,code)
    visitor.visit(tree)
    rows=[replace(c,route_status='ACTIVE_STATIC') for c in visitor.candidates]
    # All generated helpers are called by step. This intentionally isolates the two inventory layers.
    raw=Counter((c.kind,c.symbol,c.role,c.transition,c.status) for c in rows)
    logical=e.transition_inventory(rows)[PE]
    return raw,logical,any(c.status=='UNCLASSIFIED_PROTOTYPE' for c in rows)

def compare(ref,other,layer,changed):
    if ref[2] or other[2]:
        return 'review'
    if ref[layer]==other[layer]:
        return 'miss' if changed else 'stable'
    return 'detected' if changed else 'false_alarm'

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    counts={}
    tables={}
    seen=set()
    with (out/'cases.csv').open('w',newline='',encoding='utf8') as fp:
        w=csv.writer(fp)
        w.writerow(['id','batch','equivalence','mutation','target','raw','logical','raw_paired','logical_paired'])
        for i,g,s,k,eq,ch in plans():
            codes=[render(g,s,k,a,b) for a,b in [('', ''),(eq,''),('',ch),(eq,ch)]]
            traces=[oracle(c) for c in codes]
            if not (traces[0]==traces[1] and traces[2]==traces[3] and traces[0]!=traces[2]):
                raise ValueError(('invalid oracle',i))
            seen.add(repr(traces[0]))
            base,same,changed,mixed=map(inspect_source,codes)
            for batch,v in [('eq',same),('change',changed),('mixed',mixed)]:
                ref=same if batch=='mixed' else base
                values=[compare(r,v,layer,batch!='eq') for r in (base,ref) for layer in (0,1)]
                w.writerow([i,batch,eq if batch!='change' else '',ch if batch!='eq' else '',k,*values])
                for name,val in zip(('raw','logical','raw_paired','logical_paired'),values):
                    counts.setdefault(batch,{}).setdefault(name,Counter())[val]+=1
                    category=eq if batch=='eq' else ch
                    tables.setdefault(batch,{}).setdefault(category,{}).setdefault(name,Counter())[val]+=1
    summary=dict(seed=SEED,distinct_base_traces=len(seen),counts=counts,by_family=tables,
                 e0_closed=False,formal_study=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True),encoding='utf8')
    print(len(seen),json.dumps(counts))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--example',type=int)
    args=parser.parse_args()
    if args.example is None:
        run(args.output)
    else:
        _,g,s,k,eq,ch=next(p for p in plans() if p[0]==args.example)
        for a,b in [('', ''),(eq,''),('',ch),(eq,ch)]:
            code=render(g,s,k,a,b)
            print(code,oracle(code),inspect_source(code))

"""Phase 10. Separate candidate matches from Gloo-specific observations."""
import json,sys,math
from collections import Counter
from pathlib import Path
from e0_tp_compare import expected,load,read,require,audit
from e0_vocab_groups import FIELDS, audit_groups

def pattern(plan,stage):
    rules=[r for r in plan["pes"]["PE_moe"]["templates"]
           if r["template"]["communication_group"]=="tp" and r["proposed"]=="1"]
    keys=["producer_role","transition","consumer_role"]
    require(sorted(tuple(r["template"][k] for k in keys) for r in rules)==[
        ("Embedding","ReduceScatter","Norm"),("Norm","AllGather","LMHead")],"boundary rules")
    def event(site,op,shape,width=4):
        return dict(site=site,op="_c10d_functional."+op+".default",shape=shape,
                    tensor_bytes=math.prod(shape)*width,group="tp")
    body=[dict(site=e["site"],op=e["op"],shape=e["shape"],tensor_bytes=e["input_bytes"],group="tp")
          for e in expected(plan,stage)[:12]]
    gather="all_gather_into_tensor"
    if stage:
        return (body+[event("lm_head",gather,[2,16,256]),event("lm_head",gather,[4,16,1024])])*4
    return ([event("tok_embeddings",gather,[2,16],8),
             event("tok_embeddings","reduce_scatter_tensor",[4,16,256])]+body)*4

def compare(rows,base,plan):
    report=audit(rows,True,True)
    require(audit(base,True,True)==report,"summary drift")
    registered="groups" in rows[0]
    require(all(("groups" in r)==registered for r in [*rows,*base]),"mixed registry formats")
    verified=audit_groups(rows,base) if registered else None
    counts=Counter()
    for i,r in enumerate(rows):
        stage=r["stage"]
        pred=pattern(plan,stage)
        for step,record in r["runs"].items():
            events=record["events"]
            require(dict(record,events=[])==base[i]["runs"][step],"trace drift")
            forward=[{k:v for k,v in e.items() if k in FIELDS} for e in events
                     if e["site"]!="other" and e["op"].startswith("_c10d_functional.")]
            require(forward==pred,"forward")
            extra=int(step=="1")
            expect=dict(_allgather_base_=80+5*stage,_reduce_scatter_base_=16+stage,
                        all_gather_into_tensor=56+4*stage,reduce_scatter_tensor=28,
                        all_reduce=48,all_to_all_single=40+20*stage,
                        allreduce_=12+2*extra,send=4+extra,recv_=4+extra)
            require(Counter(e["op"].split(".")[1] for e in events)==expect,"operator count")
            for e in events:
                if not registered:
                    # Preserve the original E0.10 evidence. Do not infer missing groups.
                    require(set(e)==FIELDS,"unexpected legacy fields")
                    ns,op,overload=e["op"].split(".")
                    group="unresolved" if ns=="c10d" else ("ep" if op=="all_to_all_single" else "tp")
                    require(group==e["group"] and overload=="default","group")
                counts[e["group"]]+=1
    result=dict(training=report,recorded=sum(counts.values()),groups=dict(counts),
                checked_forward_events=8*3*56,template_subset_events=8*3*52,
                fixture_extra_events=8*3*4,template_count=5,full_native_topology=False)
    if registered:
        require(verified["participant_pairs"]*2==result["recorded"],"missing peer checks")
        result["group_audit"]=verified
    return result

def run(root):
    return compare(load(root/"vocab4"),load(root/"vocab5"),read(root/"candidate03.json"))

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))

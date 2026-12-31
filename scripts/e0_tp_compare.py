"""Cross-check scoped TP forward calls with the phase 03 candidate subset."""
from pathlib import Path
import argparse,json
from e0_tp_audit import audit,load,read,require,MANIFEST


def expected(plan,stage):
    cfg=read(MANIFEST)["pes"]["PE_moe"]
    parts=cfg["overrides"]["module_fqns_per_model_part"]
    layers=[p for p in parts[stage] if p.startswith("layers.")]
    rules={}
    for row in plan["pes"]["PE_moe"]["templates"]:
        t=row["template"]
        if t["communication_group"]!="tp" or row["proposed"]=="1":
            continue
        key=(t["producer_role"],t["transition"],t["consumer_role"])
        require(key not in rules,"duplicate template")
        rules[key]=row["proposed"]
    require(rules=={("Norm","AllGather","Attention"):"L",
                    ("Norm","AllGather","ColLinear"):"L",
                    ("RowLinear","ReduceScatter","Opaque"):"2*L"},"TP template drift")
    result=[]
    d=cfg["simbolos"]["D"]
    for path in layers:
        for branch in ("attention","ffn"):
            for op,batch in (("all_gather_into_tensor",2),("reduce_scatter_tensor",4)):
                result.append(dict(site=path+"."+branch,op="_c10d_functional."+op+".default",
                                   shape=[batch,16,d],input_bytes=batch*16*d*4,tp_group=True))
    return result*4


def compare(rows,baseline,plan):
    report=audit(rows,True)
    require(audit(baseline,True)==report,"summary drift")
    total=volume=0
    for i,r in enumerate(rows):
        pattern=expected(plan,r["stage"])
        for step,record in r["runs"].items():
            require(record["events"]==pattern,"unexpected communication")
            require({k:v for k,v in record.items() if k!="events"}==baseline[i]["runs"][step],
                    "instrumentation drift")
            total+=len(pattern)
            volume+=sum(x["input_bytes"] for x in pattern)
    return dict(status="TP_FORWARD_SUBSET_FP32",participant_events=total,
                participant_input_bytes=volume,matching_steps=3,matching_ranks=8,
                compared_template_count=3,training=report,e0_closed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    folder=p.parse_args().root
    print(json.dumps(compare(load(folder/"tp3"),load(folder/"tp2"),read(folder/"candidate03.json")),indent=2))

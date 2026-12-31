"""Audit the recorded CPU traces without torch or network access."""
from collections import Counter
import json,sys,math
from pathlib import Path


def audit(root):
    result=[]
    for case,base in (("llama","lf2"),("deepseek","df2")):
        for folder,n,retain in [(base,2,False),("cpu_"+case+"_2",2,True),("cpu_"+case+"_4",4,False)]:
            p=root/folder
            prior=json.loads((p/"prior.json").read_text())
            report=json.loads((p/"report.json").read_text())
            if any(report[k]!=v for k,v in prior.items()) or prior["world"]!=n or prior["case"]!=case:
                raise ValueError(folder)
            expected=Counter({"c10d::_allgather_base_":7 if retain else 14,"c10d::_reduce_scatter_base_":7,
                              "c10d::allreduce_":7 if n==4 else 0})
            if Counter(prior["expected_counts"])!=expected:
                raise ValueError("unexpected prior")
            maximum=dict(logits=0.,grad=0.,weight=0.)
            for rank in range(n):
                r=json.loads((p/f"rank-{rank}.json").read_text())
                if r["rank"]!=rank or Counter(r["events"])!=expected or not math.isfinite(r["loss"]):
                    raise ValueError("rank mismatch")
                if case=="deepseek":
                    rows=r["expert_assignments"]
                    if len(rows)!=5 or any(len(row)!=8 or sum(row)!=48 for row in rows):
                        raise ValueError("expert routing")
                for k in maximum:
                    v=r["max_errors"][k]
                    if not 0<=v<=2e-6:
                        raise ValueError("numerical mismatch")
                    maximum[k]=max(maximum[k],v)
            if maximum!=report["max_errors"] or not report["count_match"]:
                raise ValueError("summary mismatch")
            result.append(dict(case=case,world=n,retain=retain,observations=sum(expected.values())*n,
                               max_errors=maximum))
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

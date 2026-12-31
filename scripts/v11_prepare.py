from pathlib import Path
src=Path(__file__).resolve().parent
s=(src/"v10_dual.py").read_text()
s=s.replace("choices=(0,50,150)","choices=(0,50,150,500,1000)").replace("a=p.parse_args()", 'p.add_argument("--manual",action="store_true")\n    a=p.parse_args()')
s=s.replace("target=a.target,", "target=a.target,manual=a.manual,")
s=s.replace('else {}\n            plans[key]', '''else {}
            if key=="base" and args.manual:
                remaining=decision["budget_per_rank"]
                for u in b["plans"][0]["units"]:
                    size=u["events"][0]["output_bytes"]
                    if u["reshard"] and size<=remaining:
                        keep[u["path"]]=False
                        remaining-=size
                if rank==0:
                    write(args.out/"manual-{}.json".format(kind),dict(keep=keep,unused=remaining))
            plans[key]''')
s=s.replace('from v10_report import report','from v11_report import report')
r=(src/"v10_report.py").read_text().replace('require(len(x)-len(y)==d[','require(cfg.get("manual",False) or len(x)-len(y)==d[').replace('saved_input_bytes_per_rank=d["saved_input_bytes_per_rank"]','saved_input_bytes_per_rank=sum(e["input_bytes"] for e in x)-sum(e["input_bytes"] for e in y)')
assert 'remaining=decision' in s and 'cfg.get("manual"' in r
(src/"v11_dual.py").write_text(s)
(src/"v11_report.py").write_text(r)

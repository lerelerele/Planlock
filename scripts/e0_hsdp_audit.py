"""Audit HSDP numerical evidence and measured schedules for the reduced 2 x 2 runs."""
import json
import math
import sys
from pathlib import Path
from e0_reference_extractor import validate_hsdp_trace

def audit(folder):
    report=json.loads((folder/"report.json").read_text())
    validate_hsdp_trace(report)
    if report["cpu_event_adapter"] or report["precision"]!="float32" or report["steps"]!=3:
        raise ValueError("expected native FP32, three steps")
    ranks=[json.loads((folder/f"rank-{i}.json").read_text()) for i in range(4)]
    if not all([r["step"] for r in rows]==[0,1,2] for rows in ranks):
        raise ValueError("missing or reordered step")
    maxima=dict(output=0.,grad=0.,weight=0.)
    # Empirical schedule for this wrapping policy, not a normative fingerprint.
    units=2 if report["case"]=="tiny" else 1
    expected=["c10d::_allgather_base_"]*(2*units)+["c10d::_reduce_scatter_base_","c10d::allreduce_"]*units
    for step in zip(*ranks,strict=True):
        mean=sum(r["loss"] for r in step)/4
        for row in step:
            if row["events"]!=expected:
                raise ValueError("unexpected physical schedule")
            if not math.isclose(mean,row["global_loss"],rel_tol=2e-6,abs_tol=1e-8):
                raise ValueError("loss mismatch")
            for key in maxima:
                v=row["max_abs_errors"][key]
                if not 0<=v<=2e-6:
                    raise ValueError("excess numerical error")
                maxima[key]=max(maxima[key],v)
    if maxima!=report["max_abs_errors"]:
        raise ValueError("summary mismatch")
    return dict(case=report["case"],registry=report.get("torchtitan_registry",False),
                rank_steps=12,events_per_rank_step=expected,max_abs_errors=maxima)

if __name__=="__main__":
    print(json.dumps([audit(Path(p)) for p in sys.argv[1:]],indent=2))

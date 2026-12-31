import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e0_native_reconcile as native  # noqa: E402

EVIDENCE = json.loads((ROOT / "e0-nccl-pe-moe-trace-evidence.json").read_text(encoding="utf8"))


def event(op, group, sites, shape=(1, 1024, 256), phase="forward_backward"):
    return dict(op=op, group=group, sites=sites, shapes=[list(shape)], phase=phase)


@pytest.mark.parametrize("row,name", [
    (event("all_gather", "tp", ["a.py:1:redistribute"]), "forward"),
    (event("all_gather", "tp", ["a.py:1:_redistribute_backward"]), "cotangent:all_gather"),
    (event("all_reduce", "tp", ["a.py:1:forward"], (256,)), "tp gradient:256"),
    (event("all_reduce", "tp", ["torchtitan/components/loss.py:151:forward"], (256, 1)), "loss"),
    (event("broadcast", "tp", ["a.py:1:x"]), "UNKNOWN"),
])
def test_family(row, name):
    assert native.family(row) == name


def test_evidence_never_closes_e0_and_accounts_for_every_call():
    assert EVIDENCE["e0_closed"] is False and EVIDENCE["e6_computed"] is False
    assert EVIDENCE["calls_in_step"] == sum(EVIDENCE["families"].values())
    assert "UNKNOWN" not in EVIDENCE["families"]
    assert EVIDENCE["templates"] == 39 and EVIDENCE["roles_outside_vocabulary"] == []
    assert len(EVIDENCE["uncovered"]) == 9


def test_final_norm_is_the_extra_term():
    # Stage 1 reduces the 2*3 block norms once and the final norm in each of 8 microbatches.
    assert EVIDENCE["families"]["tp gradient:256"] == 4 * 6 + 4 * (6 + 8)


def test_expression_guard():
    with pytest.raises(ValueError):
        native.value("__import__('os')", {})

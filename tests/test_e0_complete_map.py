import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e0_complete_map as complete  # noqa: E402
import e0_template_reconcile as reconcile  # noqa: E402
from e0_map import MANIFEST, digest, read  # noqa: E402
from e0_native_audit import ROLES, e6  # noqa: E402

MAP = json.loads((ROOT / "e0-fingerprint-candidate.json").read_text(encoding="utf8"))
COUNTS = {"PE_dense": 37, "PE_moe": 54}


@pytest.mark.parametrize("pe", COUNTS)
def test_map_is_consistent_and_open(pe):
    block = MAP["pes"][pe]
    rows = block["templates"]
    assert MAP["e0_closed"] is False and MAP["e6_computed"] is False
    assert MAP["manifest_sha256"] == digest(read(MANIFEST))
    assert len(rows) == block["count"] == COUNTS[pe]
    assert block["fingerprint"] == digest([[r["template"], r["proposed"]] for r in rows])
    assert block["provisional_e6"] == e6([r["template"] for r in rows])
    assert {r["template"][k] for r in rows for k in ("producer_role", "consumer_role")} <= ROLES


@pytest.mark.parametrize("pe", COUNTS)
def test_every_activation_boundary_has_its_cotangent(pe):
    rows = {digest(r["template"]): r for r in MAP["pes"][pe]["templates"]}
    checked = 0
    for row in rows.values():
        t = row["template"]
        if t["tensor_signature"][2] == "activation" and t["transition"] in complete.DUAL_TRANSITION:
            other = rows[digest(complete.cotangent(t))]
            assert other["proposed"] == row["proposed"]
            assert complete.cotangent(other["template"]) == t
            checked += 1
    assert checked == {"PE_dense": 12, "PE_moe": 14}[pe]


def test_fork_rule_ignores_order_and_prefers_known_roles():
    assert complete.fork_role("ColLinear", "TPReplicatedLinear") == "ColLinear"
    assert complete.fork_role("TPReplicatedLinear", "ColLinear") == "ColLinear"
    assert complete.fork_role("Opaque", "Norm") == "Norm"
    assert complete.fork_role("Opaque") == "Opaque"
    with pytest.raises(ValueError):
        complete.fork_role("MoE")
    merged = [r for r in MAP["pes"]["PE_moe"]["templates"] if (r["template"]["producer_role"],
              r["template"]["consumer_role"], r["template"]["transition"]) == ("Norm", "ColLinear", "AllGather")]
    assert [r["proposed"] for r in merged] == ["2*L"]


def test_unlisted_calls_are_not_auxiliary():
    call = dict(op="all_reduce", group="tp", dtypes=["float32"], sites=["torchtitan/new.py:1:f"])
    assert reconcile.auxiliary(call) is None
    assert reconcile.auxiliary(dict(call, sites=["torchtitan/x.py:1:_clip_grad_norm_with_ep"])) == "gradient norm"


def test_expert_bias_is_part_of_the_fingerprint():
    def bias(pe):
        return [r for r in MAP["pes"][pe]["templates"] if r["template"]["transition"] == "AllReduce"
                and r["template"]["tensor_signature"][2] == "control_metadata"]
    assert bias("PE_dense") == []
    assert sorted((r["template"]["communication_group"], r["proposed"]) for r in bias("PE_moe")) == [
        ("dp_s", "L_moe"), ("tp", "L_moe")]
    call = dict(op="all_reduce", group="loss", dtypes=["float32"], shapes=[[3, 8]], index=0,
                sites=["torchtitan/components/optimizer.py:495:_update_expert_bias"])
    assert reconcile.auxiliary(call) is None
    assert len({site for _, site in reconcile.expert_bias(call, 1, {})}) == 3


def test_hsdp_chain_connects():
    rows = [r["template"] for r in MAP["pes"]["PE_dense"]["templates"]]
    scatters = [t for t in rows if t["tensor_signature"][2] == "grad" and t["transition"] == "ReduceScatter"]
    reduces = [t for t in rows if t["communication_group"] == "dp_r"]
    assert scatters and len(scatters) == len(reduces)
    for t in scatters:
        assert any(t["consumer_placement"] == r["producer_placement"]
                   and t["tensor_signature"] == r["tensor_signature"] for r in reduces)


def test_observed_calls_name_roles_and_reject_the_unknown():
    move = dict(mesh=["tp"], source=["P(sum)"], target=["S(1)"], shape=[1, 256, 256])
    event = dict(group="tp", op="reduce_scatter", sites=["a.py:1:x"], module="layers.3.attention.wo",
                 backward=None, redistribution=move, index=0, dtypes=["bfloat16"], shapes=[[1, 256, 256]])
    (key, site), = reconcile.observe(event, "PE_moe", [1, 256, 256])
    assert key[2:4] == ("RowLinear", "Opaque") and site == "layers.3.attention.wo"
    (key, _), = reconcile.observe(dict(event, module="layers.3.other"), "PE_moe", [1, 256, 256])
    assert key[1] == "UNKNOWN"
    assert reconcile.parameter_role("layers.0.new.weight", "PE_moe").startswith("UNKNOWN")


def test_native_moe_evidence_matches_the_current_map():
    evidence = json.loads((ROOT / "e0-nccl-pe-moe-template-evidence.json").read_text(encoding="utf8"))
    assert evidence["status"] == "ALL_TEMPLATES_MATCH" and evidence["differences"] == []
    assert evidence["trace_status"] == "NATIVE_NCCL_TRACE_COMPLETE"
    assert evidence["map_fingerprint"] == MAP["pes"]["PE_moe"]["fingerprint"]
    assert evidence["e0_closed"] is False and evidence["e6_computed"] is False

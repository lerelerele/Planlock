"""§1.7 sum rule: one canonical expression per total, as the preregistration states."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e0_map  # noqa: E402


def code(expression):
    return re.sub(r"\s+", "", expression).replace("·", "*")


def section():
    text = (ROOT / "preregistro-huella-estructural-v14.md").read_text(encoding="utf-8")
    return text.split("### 1.7 Multiplicidad", 1)[1].split("### 1.8", 1)[0]


class SumRuleTest(unittest.TestCase):
    def test_base_terms_match_the_preregistration(self):
        line = section().split("**Términos base:**", 1)[1].split("\n\n", 1)[0]
        self.assertEqual({code(t) for t in re.findall(r"`([^`]+)`", line)}, set(e0_map.BASE_TERMS))

    def test_calibrated_instances_follow_from_the_rule(self):
        cases = {("L", "L"): "2*L", ("L_moe", "L_moe"): "2*L_moe",
                 ("L-L_moe", "L_dense"): "2*(L-L_moe)", ("1", "L", "L"): "2*L+1",
                 ("1", "2*L"): "2*L+1", ("L", "L_dense"): "2*L-L_moe"}
        for terms, expected in cases.items():
            self.assertEqual(e0_map.canonical_sum(terms), expected, terms)
        listed = section().split("**Instancias calibradas en E0**", 1)[1]
        documented = {code(t) for t in re.findall(r"^- `([^`]+)`:", listed, flags=re.MULTILINE)}
        # 2*L-L_moe is canonical but no reference template uses it (docs/E0-pendientes.md).
        self.assertEqual(documented, set(cases.values()) - {"2*L-L_moe"})

    def test_form_depends_only_on_the_total(self):
        same_total = [("L", "L-L_moe"), ("2*L", "L_moe", "L-L_moe", "L-L_moe"), ("L_dense", "L")]
        self.assertEqual({e0_map.canonical_sum(t) for t in same_total[::2]}, {"2*L-L_moe"})
        self.assertEqual(e0_map.canonical_sum(same_total[1]), "4*L-L_moe")
        self.assertEqual(e0_map.canonical_sum(["L", "L_moe", "1"]),
                         e0_map.canonical_sum(["1", "L_moe", "L"]))

    def test_single_terms_are_already_canonical(self):
        for term in e0_map.TERMS:
            self.assertEqual(e0_map.canonical_sum([term]), term)

    def test_factored_and_expanded_forms(self):
        self.assertEqual(e0_map.canonical_sum(["P-1", "P-1"]), "2*(P-1)")
        self.assertEqual(e0_map.canonical_sum(["L_moe", "L-L_moe"]), "L")
        self.assertEqual(e0_map.canonical_sum(["P-1", "L"]), "L+P-1")
        self.assertEqual(e0_map.canonical_sum(["1", "1"]), "2")

    def test_rejects_terms_outside_the_rule(self):
        for term in ("L*L_moe", "E", "L/2", "-L", "L+1", "2*(L+1)", ""):
            with self.assertRaises(ValueError):
                e0_map.canonical_sum([term])
        with self.assertRaises(ValueError):
            e0_map.canonical_sum([])


if __name__ == "__main__":
    unittest.main()

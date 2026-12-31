"""§1.7 names every multiplicity expression the candidate map may emit."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e0_map  # noqa: E402


def prereg_terms():
    text = (ROOT / "preregistro-huella-estructural-v14.md").read_text(encoding="utf-8")
    section = text.split("### 1.7 Multiplicidad", 1)[1].split("\n\n", 2)[1]
    listed = section.split("simbólica:", 1)[1]
    return {re.sub(r"\s+", "", term).replace("·", "*")
            for term in re.findall(r"`([^`]+)`", listed)}


class MultiplicityAmendmentTest(unittest.TestCase):
    def test_map_terms_match_the_preregistration(self):
        self.assertEqual(prereg_terms(), e0_map.TERMS | e0_map.MERGED)

    def test_merged_terms_are_only_the_two_amended_sums(self):
        self.assertEqual(e0_map.MERGED, {"2*L+1", "2*L-L_moe"})
        self.assertFalse(e0_map.MERGED & e0_map.TERMS)


if __name__ == "__main__":
    unittest.main()

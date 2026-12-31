import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from e0_explicit import analyze, compare
from e0_extra_cases import cases
from e0_mutations import plans, render

PREFIX="from torch.distributed._functional_collectives import all_reduce as ar\n"
BASE=PREFIX+"def step(x): return ar(x,'sum','tp')"


class ExplicitTests(unittest.TestCase):
    def test_extra_families(self):
        for name,want,a,b in list(cases())[:12]:
            with self.subTest(name=name):
                self.assertEqual(compare(analyze(a),analyze(b)),want)

    def test_mutation_grid(self):
        for i,g,s,k,eq,ch in plans():
            if i>=100:
                break
            with self.subTest(eq=eq,ch=ch):
                a=analyze(render(g,s,k))
                b=analyze(render(g,s,k,eq))
                c=analyze(render(g,s,k,eq,ch))
                self.assertEqual(compare(a,b),"stable")
                self.assertEqual(compare(b,c),"detected")

    def test_alias_shadow(self):
        self.assertEqual(analyze(BASE.replace("step(x)", "step(x,ar)"))["status"],"review")

    def test_recursive_helper(self):
        self.assertEqual(analyze("def step(x): return step(x)")["status"],"review")

    def test_dynamic_callee(self):
        self.assertEqual(analyze("def step(x): return getattr(x,'ar')(x)")["status"],"review")

    def test_two_unknowns_are_not_stable(self):
        a=analyze("def step(x): return external(x)")
        self.assertEqual(compare(a,a),"review")

    def test_optional_call(self):
        a=analyze(PREFIX+"def step(x): return x and ar(x,'sum','tp')")
        self.assertEqual(a["status"],"review")

    def test_large_loop(self):
        a=analyze(PREFIX+"def step(x):\n    for i in range(9999): x = ar(x,'sum','tp')")
        self.assertEqual(a["status"],"review")

    def test_unknown_branch(self):
        a=analyze(PREFIX+"def step(x):\n    if x: return opaque(x)\n    return x")
        self.assertEqual(a["status"],"review")

    def test_single_branch_vs_double(self):
        a=analyze(PREFIX+"def step(x):\n    if x: return ar(x,'sum','tp')\n    return ar(x,'sum','tp')")
        self.assertEqual(compare(a,analyze(BASE)),"stable")
        self.assertEqual(compare(a,analyze(PREFIX+"def step(x): return ar(ar(x,'sum','tp'),'sum','tp')")),"detected")

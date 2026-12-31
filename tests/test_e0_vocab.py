from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_vocab_audit import compare,load,read
ROOT=Path(__file__).resolve().parents[2]

@unittest.skipUnless((ROOT/"vocab-report.json").exists(),"External evidence")
class Vocab(unittest.TestCase):
    def setUp(self):
        self.rows=load(ROOT/"vocab4")
        self.base=load(ROOT/"vocab5")
        self.plan=read(ROOT/"candidate03.json")

    def reject(self):
        with self.assertRaises(ValueError):
            compare(self.rows,self.base,self.plan)

    def test_summary(self):
        self.assertEqual(compare(self.rows,self.base,self.plan),read(ROOT/"vocab-report.json"))

    def test_missing_embedding(self):
        del self.rows[0]["placements"]["tok_embeddings.weight"]
        self.reject()

    def test_projection(self):
        self.rows[4]["placements"]["lm_head.weight"].reverse()
        self.reject()

    def test_missing_call(self):
        self.rows[2]["runs"]["2"]["events"].pop()
        self.reject()

    def test_wrong_bytes(self):
        next(e for e in self.rows[6]["runs"]["1"]["events"] if e["site"]=="lm_head")["tensor_bytes"]+=1
        self.reject()

    def test_group(self):
        next(e for e in self.rows[3]["runs"]["3"]["events"] if e["group"]=="ep")["group"]="tp"
        self.reject()

    def test_incomplete_plan(self):
        rules=self.plan["pes"]["PE_moe"]["templates"]
        rules.remove(next(r for r in rules if r["template"]["consumer_role"]=="LMHead" and r["template"]["communication_group"]=="tp"))
        self.reject()

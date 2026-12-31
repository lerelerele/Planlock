from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_tp_compare import compare,load,read,audit
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"tp-trace-report.json").exists(),"External evidence")
class CombinedTP(unittest.TestCase):
    def setUp(self):
        self.rows=load(ROOT/"tp3")
        self.base=load(ROOT/"tp2")
        self.plan=read(ROOT/"candidate03.json")
        self.run=self.rows[0]["runs"]["1"]

    def reject(self):
        with self.assertRaises(ValueError):
            compare(self.rows,self.base,self.plan)

    def test_summary(self):
        self.assertEqual(compare(self.rows,self.base,self.plan),read(ROOT/"tp-trace-report.json"))

    def test_ffn(self):
        self.assertEqual(audit(load(ROOT/"tp1")),read(ROOT/"tp-ffn-report.json"))

    def test_wrong_axis(self):
        self.rows[0]["placements"]["layers.0.attention.wo.weight"]=["S(0)","S(0)"]
        self.reject()

    def test_missing_event(self):
        self.run["events"].pop()
        self.reject()

    def test_group(self):
        self.run["events"][0]["tp_group"]=False
        self.reject()

    def test_size(self):
        self.run["events"][1]["input_bytes"]*=2
        self.reject()

    def test_instrumentation(self):
        self.run["params"]["layers.0.attention.wq.weight"]["grad"]="b"*64
        self.reject()

    def test_missing_matrix(self):
        self.rows[6]["placements"].popitem()
        self.reject()

    def test_count(self):
        for row in self.plan["pes"]["PE_moe"]["templates"]:
            if row["template"]["communication_group"]=="tp":
                row["proposed"]="2*L"
        self.reject()

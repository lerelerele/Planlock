from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_pp_ep_audit import audit,load,read
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"pp-ep-report.json").exists(),"External evidence")
class Combined(unittest.TestCase):
    def setUp(self):
        self.rows=load(ROOT/"ppep2")

    def reject(self):
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_summary(self):
        self.assertEqual(audit(self.rows),read(ROOT/"pp-ep-report.json"))

    def test_rank(self):
        self.rows.pop()
        self.reject()

    def test_missing_exchange(self):
        self.rows[0]["calls"]["layers.1.moe.router"].pop()
        self.reject()

    def test_load(self):
        self.rows[7]["loads"]["layers.5.moe.router"][1][1]+=1
        self.reject()

    def test_owner(self):
        self.rows[3]["owner"]=0
        self.reject()

    def test_grad(self):
        next(iter(self.rows[2]["grads"].values()))["outside"]=1
        self.reject()

    def test_logits(self):
        self.rows[4]["distributed_vs_local"]["max_abs"]=0.001
        self.reject()

    def test_schedule(self):
        self.rows[6]["trace"].reverse()
        self.reject()

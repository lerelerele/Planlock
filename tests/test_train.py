from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_train_audit import audit,load,read
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"train-report.json").exists(),"External evidence")
class Training(unittest.TestCase):
    def setUp(self):
        self.rows=load(ROOT/"train1")

    def reject(self):
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_summary(self):
        self.assertEqual(audit(self.rows),read(ROOT/"train-report.json"))

    def test_missing_step(self):
        del self.rows[5]["runs"]["2"]
        self.reject()

    def test_desync(self):
        for field in ("exp_avg","exp_avg_sq","weight","grad"):
            self.rows=load(ROOT/"train1")
            next(iter(self.rows[1]["runs"]["3"]["params"].values()))[field]="a"*64
            self.reject()

    def test_restart(self):
        for row in self.rows[:4]:
            next(iter(row["runs"]["2"]["params"].values()))["before"]="0"*64
        self.reject()

    def test_skipped_update(self):
        for row in self.rows[:4]:
            p=next(iter(row["runs"]["3"]["params"].values()))
            p["weight"]=p["before"]
        self.reject()

    def test_invalid_loss(self):
        self.rows[7]["runs"]["1"]["loss"]=float("nan")
        self.reject()

    def test_wrong_optim(self):
        self.rows[6]["fused"]=False
        self.reject()

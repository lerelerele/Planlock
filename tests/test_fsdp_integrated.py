from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_fsdp_audit import audit,load,read
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"fsdp-report.json").exists(),"External evidence")
class Sharded(unittest.TestCase):
    def setUp(self):
        self.rows=load(ROOT/"fs1")

    def reject(self):
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_summary(self):
        self.assertEqual(audit(self.rows),read(ROOT/"fsdp-report.json"))

    def test_missing_shard(self):
        self.rows.pop()
        self.reject()

    def test_wrong_mesh(self):
        self.rows[0]["members"]=[0,1]
        self.reject()

    def test_unsharded(self):
        self.rows[3]["owned_numel"]=self.rows[3]["reference_numel"]
        self.reject()

    def test_moment(self):
        self.rows[7]["runs"]["2"]["control_error"]["exp_avg_sq"]=1.
        self.reject()

    def test_gradient(self):
        self.rows[2]["runs"]["3"]["sync_error"]=1.
        self.reject()

    def test_output(self):
        self.rows[4]["runs"]["2"]["output_error"]=1.
        self.reject()

    def test_continuity(self):
        for row in self.rows[:2]:
            next(iter(row["runs"]["2"]["params"].values()))["before"]="0"*64
        self.reject()

    def test_previous_loss(self):
        old=read(ROOT/"train-report.json")["steps"]
        new=audit(self.rows)["steps"]
        for a,b in zip(old,new,strict=True):
            self.assertLess(abs(a["mean_loss"]-b["mean_loss"]),1e-6)

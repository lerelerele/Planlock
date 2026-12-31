import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_distributed_audit import audit,verify_bridge,verify_dense,verify_pp,read
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"distributed.json").is_file(),"External evidence required")
class Evidence(unittest.TestCase):
    def records(self,folder,n=8):
        return [read(ROOT/folder/f"rank{i}.json") for i in range(n)]

    def test_summary(self):
        self.assertEqual(audit(ROOT),read(ROOT/"distributed.json"))

    def test_drop_rank(self):
        with self.assertRaises(ValueError):
            verify_bridge(self.records("bridge1")[:-1])

    def test_split(self):
        rows=self.records("bridge1")
        rows[1]["cases"]["empty"]["received"][0]+=1
        with self.assertRaises(ValueError):
            verify_bridge(rows)

    def test_expert_count(self):
        rows=self.records("bridge1")
        rows[0]["cases"]["balanced"]["counts"]=[11,13,12,12]
        with self.assertRaises(ValueError):
            verify_bridge(rows)

    def test_replica(self):
        rows=self.records("dense1")
        rows[2]["groups"]["dp_replicate"]=[2,7]
        with self.assertRaises(ValueError):
            verify_dense(rows)

    def test_missing_reduce(self):
        rows=self.records("dense1")
        rows[5]["events"].pop()
        with self.assertRaises(ValueError):
            verify_dense(rows)

    def test_wrong_direction(self):
        rows=self.records("pp1",2)
        rows[1]["events"][-1][0]="receive"
        with self.assertRaises(ValueError):
            verify_pp(rows,rows[0]["parts"])

    def test_missing_grad(self):
        rows=self.records("pp1",2)
        rows[0]["grad_errors"].popitem()
        with self.assertRaises(ValueError):
            verify_pp(rows,rows[0]["parts"])

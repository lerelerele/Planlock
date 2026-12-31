from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_schedule_audit import audit,verify,read
ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT/"schedule-report.json").exists(),"External evidence")
class Schedule(unittest.TestCase):
    def setUp(self):
        self.rows=[read(ROOT/"schedule3"/f"PE_moe-741-{i}.json") for i in range(2)]

    def reject(self):
        with self.assertRaises(ValueError):
            verify(self.rows,"PE_moe",741)

    def test_summary(self):
        self.assertEqual(audit(ROOT/"schedule3"),read(ROOT/"schedule-report.json"))

    def test_wrong_order(self):
        self.rows[0]["runs"]["2"]["trace"][0][0]="B"
        self.reject()

    def test_missing_router(self):
        self.rows[1]["runs"]["4"]["router"].popitem()
        self.reject()

    def test_missing_gradient(self):
        self.rows[0]["runs"]["8"]["grad_errors"].popitem()
        self.reject()

    def test_hide_difference(self):
        self.rows[1]["runs"]["4"]["scheduled_vs_full"]["outside"]=0
        self.reject()

    def test_wrong_schedule(self):
        self.rows[0]["schedule"]="GPipe"
        self.reject()

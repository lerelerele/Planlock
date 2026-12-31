import sys,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from planlock_v5 import bundle,compare,SCOPE,validate


def plans(sizes,groups=((0,1),)):
    rows=[]
    for rank in range(sum(map(len,groups))):
        group=next(g for g in groups if rank in g)
        events=[dict(op="AG",ranks=list(group),input_bytes=s,output_bytes=2*s) for s in sizes]
        rows.append(dict(schema=4,scope=SCOPE,units=[dict(events=events)],events=events))
    return bundle(rows,"test")


class Gate(unittest.TestCase):
    def test_equal_permuted(self):
        self.assertEqual(compare(plans([1,2]),plans([2,1]))["decision"],"PASS")

    def test_equal_total_higher_peak(self):
        self.assertEqual(compare(plans([4,4]),plans([2,6]))["decision"],"REGRESSION")

    def test_equal_peak_changed_distribution(self):
        self.assertEqual(compare(plans([4,4,8]),plans([2,6,8]))["decision"],"REVIEW")

    def test_topology(self):
        a,b=plans([4],((0,1),(2,3))),plans([4],((0,2),(1,3)))
        self.assertEqual(compare(a,b)["decision"],"REVIEW")

    def test_duplicate(self):
        d=compare(plans([4]),plans([4,4]))
        self.assertEqual(d["decision"],"REGRESSION")
        self.assertEqual(d["changes"][0]["delta"]["calls"],1)

    def test_missing_peer(self):
        a=plans([4])
        a["plans"][1]=plans([8])["plans"][1]
        with self.assertRaises(ValueError):
            validate(a)

    def test_missing_rank(self):
        a=plans([4])
        a["plans"].pop()
        with self.assertRaises(ValueError):
            validate(a)

    def test_different_workload(self):
        self.assertEqual(compare(plans([4]),dict(plans([4]),workload="other"))["decision"],"REVIEW")

    def test_decrease(self):
        self.assertEqual(compare(plans([2,4]),plans([2]))["decision"],"REVIEW")

    def test_json_roundtrip(self):
        a=compare(plans([2]),plans([3,5,4]))
        self.assertEqual(json.loads(json.dumps(a)),a)
        self.assertEqual(compare(plans([2]),plans([4,5,3])),a)

    def test_hidden_increase(self):
        a=plans([4],((0,1),(2,3)))
        b=plans([2],((0,1),(2,3)))
        b["plans"][:2]=plans([6])["plans"]
        self.assertEqual(compare(a,b)["decision"],"REGRESSION")

    def test_negative_bytes(self):
        with self.assertRaises(ValueError):
            validate(plans([-1]))

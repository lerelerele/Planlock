"""Protocol and decision tests using tiny deterministic inventories, without torch."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from protocol import MIB, read, setup, write
from test_matrix import fixture
from audit14 import audit, finish, load_calibration
from machine import inventory
from tune import recommend
from confirm import aggregate, combine, freeze, inspect, schedule, validate_lock


def row(ms, peak, pool, saved=0, over=False):
    return dict(median_ms=ms, peak=peak*MIB, startup=peak*MIB, reserve=pool*MIB,
                startup_reserve=pool*MIB, saved_inputs=100*saved, fsdp_calls=32-saved,
                overruns=[{"rank": 1}] if over else [])


class Decisions(unittest.TestCase):
    def setUp(self):
        self.rows = dict(base=row(100, 280, 406), early=row(60, 310, 460, 5, True),
                         light=row(103, 280, 416, 2), replay=row(119, 268, 376),
                         compact=row(116, 268, 418, 5), tail_r6=row(114, 272, 422, 5))
        self.study = dict(phase="test", gpu=True, memory_metric="cuda_allocated", results=self.rows)

    def test_three_goals(self):
        d = recommend(self.study)
        self.assertEqual([v["best_observed"] for v in d["goals"].values()], ["base", "replay", "tail_r6"])
        self.assertEqual(d["goals"]["communication"]["best_manual"], "compact")
        self.assertIn("early", d["rejected"])
        self.assertTrue(all(v["default"] == "base" and not v["confirmed"] for v in d["goals"].values()))

    def test_time_constraint(self):
        d = recommend(self.study, slowdown_pct=5)
        self.assertEqual(d["goals"]["communication"]["best_observed"], "light")

    def test_reserve_and_peak(self):
        d = recommend(self.study, allocated_mib=270, reserved_mib=406)
        self.assertEqual(d["eligible"], ["replay"])
        self.assertIsNone(d["goals"]["memory"]["default"])
        self.assertEqual(d["goals"]["speed"]["status"], "capacity_unverified")

    def test_no_fit(self):
        d = recommend(self.study, allocated_mib=267)
        self.assertFalse(d["eligible"])
        for g in d["goals"].values():
            self.assertEqual(g["status"], "no_fit")
            self.assertIsNone(g["default"])
            self.assertIsNone(g["best_observed"])

    def test_startup_binds(self):
        self.rows["replay"]["startup_reserve"] = 407*MIB
        self.assertFalse(recommend(self.study, 270, 406)["eligible"])
        self.rows["replay"]["startup"] = 271*MIB
        self.assertNotIn("replay", recommend(self.study, 270)["eligible"])

    def test_bad_arguments(self):
        for x in (-1, float("inf"), float("nan")):
            for field in ("slowdown_pct", "allocated_mib", "reserved_mib"):
                with self.assertRaises(ValueError):
                    recommend(self.study, **{field: x})
        with self.assertRaises(ValueError):
            recommend(dict(self.study, gpu=False), reserved_mib=420)
        with self.assertRaises(ValueError):
            recommend(self.study, allocated_mib=0)

    def test_best_manual_before_threshold(self):
        self.rows["light"]["median_ms"] = 93
        self.rows["tail_r6"]["median_ms"] = 92
        goal = recommend(self.study)["goals"]["speed"]
        self.assertEqual(goal["best_manual"], "light")
        self.assertIsNone(goal["proposal"])
        self.rows["tail_r6"]["median_ms"] = 87
        goal = recommend(self.study)["goals"]["speed"]
        self.assertEqual(goal["proposal"]["reference"], "light")
        self.assertFalse(goal["confirmed"])

    def test_manual_not_new_policy(self):
        self.rows["light"]["median_ms"] = 95
        self.assertEqual(recommend(self.study)["goals"]["speed"]["proposal"]["scope"], "manual_versus_base")

    def test_cpu_and_previous_rounds_are_exploratory(self):
        self.rows["light"]["median_ms"] = 91
        for report in [dict(self.study, gpu=False), dict(self.study, phase="E0.13")]:
            goal = recommend(report)["goals"]["speed"]
            self.assertIsNone(goal["proposal"])
            self.assertEqual(goal["status"], "exploratory_only")

    def test_unstable_repeat(self):
        self.rows["torch_match"] = row(90, 280, 420, 5, True)
        d = recommend(self.study)
        self.assertIn("compact", d["rejected"])
        self.assertIn("torch_match", d["rejected"])

    def test_smi(self):
        out = "Tesla T4, 15000, 14500, 3, 16, 580\nTesla T4, 15000, 13000, 3, 16, 580"
        links = "  GPU0 GPU1\nGPU0 X PHB\nGPU1 PHB X"
        with patch("machine.smi", side_effect=[out, links]) as smi:
            data = inventory()
            self.assertIn("pcie.link.gen.max", smi.call_args_list[0].args[0])
            self.assertEqual(data["links"], [["X", "PHB"], ["PHB", "X"]])
            self.assertEqual(len(data["devices"]), 2)

    def test_smi_fallback(self):
        with patch("machine.smi", side_effect=["", "Tesla T4, 15000, 14500, 580", ""]):
            self.assertEqual(inventory()["devices"][0]["driver"], "580")


def make_records(out, spec, hw, cfg, order, steps):
    out.mkdir()
    for name, data in [("plan", spec), ("hardware", hw), ("config", cfg)]:
        write(out / (name + ".json"), data)
    for block in order:
        rep = block["rep"]
        for key in block["order"]:
            folder = out / f"{rep}-{key}"
            folder.mkdir()
            plan = cfg["plans"][key]
            for rank in range(2):
                calls = [e for u in spec["plans"][rank]["units"]
                         for e in u["events"][int(u["path"] in plan["keep"]):]]
                total = cfg["warm"] + 1 + steps
                states = {str(i): dict.fromkeys(("weights", "gradients", "exp_avg", "exp_avg_sq"), "a"*64)
                          for i in (1, cfg["warm"] + 1, total)}
                outputs = [dict(loss=1., digest=f"{rep:064x}")] * total
                memory = [dict(peak_allocated=90, start_allocated=50, peak_reserved=110, increment=40)] * steps
                ms = [90 if key == "k3_r1" else 100] * steps
                write(folder / f"rank{rank}.json",
                      dict(policy=key, rep=rep, rank=rank, backend="nccl", torch="test", device="test",
                           parameters=28342016, init="b"*64, checks=states, outputs=outputs, ms=ms,
                           memory=memory, startup_allocated=110, startup_reserved=120,
                           events=dict(fsdp=calls, tp=[["op", 4]])))


class Integrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.spec = fixture()
        self.hw = dict(gpu=True, torch="test", devices=[dict(model="test")]*2)
        self.cfg = setup(self.spec, self.hw)
        make_records(self.root, self.spec, self.hw, self.cfg, self.cfg["schedule"], self.cfg["steps"])
        finish(self.root, 18.5)

    def test_fingerprint_and_order(self):
        self.assertEqual(len(self.cfg["plans"]), 10)
        a, b = self.cfg["schedule"]
        self.assertEqual(a["order"], b["order"][::-1])
        self.assertNotEqual(self.cfg["fingerprint"], setup(self.spec, dict(self.hw, torch="changed"))["fingerprint"])
        self.assertEqual(load_calibration(self.root)["calibration_seconds"], 18.5)
        with self.assertRaises(ValueError):
            setup(self.spec, self.hw, 1)

    def test_rank_drift(self):
        record = self.root / "15-compact/rank1.json"
        data = read(record)
        data["checks"]["1"]["exp_avg_sq"] = "e"*64
        record.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_failure_file(self):
        write(self.root / "15-light/failure.json", dict(oom=True))
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_incomplete(self):
        (self.root / "15-light/rank1.json").unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            load_calibration(self.root)

    def test_timing_modified(self):
        file = self.root / "14-base/rank1.json"
        data = read(file)
        data["ms"][1] = 100.1
        file.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_calibration(self.root)

    def test_lock(self):
        lock = freeze(self.root, "speed", {})
        lock["proposal"]["key"] = "light"
        with self.assertRaises(ValueError):
            validate_lock(self.root, lock)

    def test_no_spurious_confirmation(self):
        with self.assertRaises(ValueError):
            freeze(self.root, "memory", {})
        lock = freeze(self.root, "speed", {}, smoke=True)
        with self.assertRaises(ValueError):
            aggregate(lock, [])

    def test_full_confirmation(self):
        lock = freeze(self.root, "speed", {})
        paths = []
        for n in range(1, 6):
            order = schedule(lock, n)
            self.assertEqual(order[0]["order"], order[1]["order"][::-1])
            folder = self.root.parent / str(n)
            make_records(folder, self.spec, self.hw, self.cfg, order, lock["steps"])
            write(folder / "schedule.json", order)
            write(folder / "lock.json", lock)
            write(folder / "session.json", inspect(self.root, lock, folder, n))
            paths.append(folder)
        result = combine(self.root, lock, paths)
        self.assertTrue(result["meets_threshold"])
        self.assertEqual(result["pairs"], 100)
        self.assertEqual(result["median_gain_pct"], 10)
        with self.assertRaises(ValueError):
            combine(self.root, lock, [paths[0]]*5)

    def test_gate(self):
        lock = freeze(self.root, "speed", {})
        rows = [dict(session=i+1, pairs=20, gain_pct=g, violations={}) for i, g in enumerate([8, 8, 6, -1, -3])]
        self.assertFalse(aggregate(lock, rows)["meets_threshold"])
        rows[3]["gain_pct"] = 1
        self.assertTrue(aggregate(lock, rows)["meets_threshold"])
        rows[2]["violations"] = {"light": ["control_por_proceso"]}
        self.assertFalse(aggregate(lock, rows)["meets_threshold"])


if __name__ == "__main__":
    unittest.main()

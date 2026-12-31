"""Offline checks for device occupancy, timer handling and request accounting."""
import io
import json
import unittest
from unittest.mock import patch
import baseline


class BaselineTest(unittest.TestCase):
    def test_idle_control(self):
        baseline.check_idle([dict(free_mib=9000,util_pct=4)])
        with self.assertRaises(RuntimeError):
            baseline.check_idle([dict(free_mib=9050,util_pct=65)])
        with self.assertRaises(RuntimeError):
            baseline.check_idle([dict(free_mib=700,util_pct=0)])

    def test_single_gpu(self):
        with patch.object(baseline.subprocess,"check_output",return_value="GPU, 16000, 8030, 0, A\n"*2):
            with self.assertRaises(RuntimeError):baseline.device()

    def test_percentile(self):
        self.assertEqual(baseline.percentile(list(range(20,0,-1)),.95),19)

    def test_first_visible_response(self):
        lines=[dict(response=""),dict(response="test"),dict(done=True,eval_count=64,eval_duration=500_000_000)]
        stream=io.BytesIO(b"".join(json.dumps(s).encode()+b"\n" for s in lines))
        with patch.object(baseline,"api",return_value=stream),patch.object(baseline.time,"perf_counter",side_effect=[1,1.125,2]):
            r=baseline.request("test",4096,64,3)
        self.assertEqual(r["ttft_ms"],125)
        self.assertEqual(r["decode_tps"],128)

    def test_cut_stream(self):
        with patch.object(baseline,"api",return_value=io.BytesIO(b'{"response":"test"}\n')):
            with self.assertRaises(RuntimeError):baseline.request("test",4096,64,3)


if __name__=="__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v9_report
from v9_notebook import build


class Notebook(unittest.TestCase):
    def test_cells(self):
        for cell in build()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"cell","exec")

    def test_single(self):
        def read(p):
            if p.name=="config.json":
                return dict(world=1,pairs=2,cuda=False)
            return dict(matched=False,parameters=10,rows=[{"single":dict(ms=i,loss=2.)} for i in [3,5]])
        with patch.object(v9_report,"read",read):
            r=v9_report.report(Path("."))["llama"]
            self.assertEqual(r["single_median_ms"],4)
            self.assertNotIn("wins",r)

    def test_missing(self):
        def read(p):
            if p.name=="config.json":
                return dict(world=2,pairs=12,cuda=False)
            return dict(matched=True,parameters=10,rows=[])
        with patch.object(v9_report,"read",read), self.assertRaises(ValueError):
            v9_report.report(Path("."))

    def test_gpu_fields(self):
        def read(p):
            if p.name=="config.json":
                return dict(world=1,pairs=2,cuda=True)
            return dict(matched=False,parameters=10,rows=[{"single":dict(ms=i,loss=2.,peak_allocated=i*10)} for i in [3,5]])
        with patch.object(v9_report,"read",read):
            self.assertEqual(v9_report.report(Path("."))["deepseek"]["single_peak_allocated_bytes"],50)

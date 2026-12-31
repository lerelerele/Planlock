import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e0_reference_extractor as e

REL = "torchtitan/models/common/decoder_sharding.py"
CATALOG = json.loads(Path(e.__file__).with_name("e0_reviewed_calls.json").read_text(encoding="utf8"))
CALL = next(iter(CATALOG[REL]["colwise_config"]))
IMPORT = "from torchtitan.protocols.sharding import ShardingConfig\n"


def resolve(text):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / REL).parent.mkdir(parents=True)
        (root / REL).write_text(text, encoding="utf8")
        return e.resolved_inventory(root, "PE_dense", REL, {"colwise_config": "ACTIVE_STATIC",
                                    "rowwise_config": "ACTIVE_STATIC", "builder": "ACTIVE_STATIC"})


class StructuralTests(unittest.TestCase):
    def test_shifted_transition(self):
        call = next(iter(CATALOG[REL]["rowwise_config"]))
        row, = resolve(IMPORT + "\n" * 100 + "def rowwise_config(): return " + call)
        self.assertEqual(row.transition, "ReduceScatter")
        self.assertEqual(row.line, 102)

    def test_changed_placement(self):
        row, = resolve(IMPORT + "def colwise_config(): return " + CALL.replace("S(0)", "S(1)"))
        self.assertEqual(row.status, "UNCLASSIFIED_PROTOTYPE")
        self.assertIsNone(row.transition)

    def test_helper_preserves_actual_location(self):
        row, = resolve(IMPORT + "def colwise_config(): return builder()\ndef builder(): return " + CALL)
        self.assertEqual((row.enclosing_function, row.line, row.role), ("builder", 3, "ColLinear"))

    def test_shared_helper_not_assumed(self):
        row, = resolve(IMPORT + "def colwise_config(): return builder()\ndef other(): return builder()\ndef builder(): return " + CALL)
        self.assertIsNone(row.role)

    def test_dynamic_alias(self):
        text = "from importlib import import_module as load\ndef colwise_config(): return "
        row, = resolve(text + 'load("torchtitan.protocols.sharding").' + CALL)
        self.assertEqual(row.role, "ColLinear")
        self.assertEqual(resolve(text + 'load("other").' + CALL), [])

    def test_unknown_module_requires_review(self):
        with self.assertRaisesRegex(ValueError, "Unresolved dynamic"):
            resolve("import importlib\ndef colwise_config(): return importlib.import_module(name)." + CALL)

    def test_catalog_stable(self):
        for file in CATALOG.values():
            for rules in file.values():
                for text in rules:
                    self.assertEqual(ast.unparse(ast.parse(text, mode="eval")), text)

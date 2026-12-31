import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from e0_reference_extractor import InventoryVisitor

IMPORT = "from torchtitan.protocols.sharding import ShardingConfig as Config\n"


def scan(source):
    visitor = InventoryVisitor("PE_dense", "example.py", source)
    visitor.visit(ast.parse(source))
    return visitor.candidates


class AliasTests(unittest.TestCase):
    def test_import_alias_preserves_symbol_and_source(self):
        rows = scan(IMPORT + "def colwise_config():\n    return Config()")
        self.assertEqual([r.symbol for r in rows], ["ShardingConfig"])
        self.assertIn("Config()", rows[0].evidence)
        self.assertEqual(rows[0].line, 3)

    def test_module_alias(self):
        rows = scan("import torchtitan.protocols.sharding as sh\nsh.ShardingConfig()")
        self.assertEqual([r.symbol for r in rows], ["ShardingConfig"])

    def test_local_import(self):
        rows = scan("def f():\n    " + IMPORT + "    Config()\nConfig()")
        self.assertEqual(len(rows), 1)

    def test_other_package(self):
        self.assertFalse(scan("from other import ShardingConfig\nShardingConfig()"))
        self.assertFalse(scan("from other import ShardingConfig as Config\nConfig()"))

    def test_shadow(self):
        for body in ("def f(Config): Config()", "def f():\n    Config = other\n    Config()",
                     "def f():\n    def Config(): pass\n    Config()",
                     "lambda Config: Config()", "[Config() for Config in others]"):
            with self.subTest(body=body):
                self.assertEqual(len(scan(IMPORT + body + "\nConfig()")), 1)

    def test_nested_function(self):
        self.assertEqual(len(scan(IMPORT + "def f():\n    def g(): return Config()")), 1)

    def test_functional_collectives(self):
        for module in ("torch.distributed", "torch.distributed._functional_collectives"):
            source = f"from {module} import all_to_all_single as exchange\nexchange()"
            self.assertEqual([r.symbol for r in scan(source)], ["all_to_all_single"])

    def test_ambiguous_rebinding(self):
        self.assertFalse(scan(IMPORT + "if flag: Config = other\nConfig()"))

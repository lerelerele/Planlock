"""Run against an unmodified pinned TorchTitan checkout. No model code is executed."""
from pathlib import Path
import tempfile, sys, shutil, json, ast
from collections import Counter
from dataclasses import replace

project, titan = map(Path, sys.argv[1:3])
sys.path.insert(0, str(project / "scripts"))
import e0_reference_extractor as e

rel = "torchtitan/models/common/decoder_sharding.py"
source = (titan / rel).read_text(encoding="utf8")
manifest = json.loads((project / "e0-manifest-candidate.json").read_text(encoding="utf8"))
start = source.index("    return ShardingConfig(", source.index("def colwise_config("))
end = source.index("def rowwise_config(", start)
block = source[start:end]
alias = source.replace("ShardingConfig", "ConfigAlias").replace(
    "LocalMapConfig, ConfigAlias, SpmdLayout", "LocalMapConfig, ShardingConfig as ConfigAlias, SpmdLayout")
variants = {
    "original": source,
    "comment": "# header\n" + source,
    "alias": alias,
    "helper": source[:start] + "    return _build_col()\n\ndef _build_col():\n" + source[start:],
    "reformat": ast.unparse(ast.parse(source)),
    "temporary": source[:start] + block.replace("return ", "cfg = ").rstrip()+"\n    return cfg\n\n"+source[end:],
    "dynamic_literal": "import importlib\n" + source.replace(
        "return ShardingConfig(", 'return importlib.import_module("torchtitan.protocols.sharding").ShardingConfig(', 1),
}
# Keep future statements at the start of the module.
variants["dynamic_literal"] = variants["dynamic_literal"].removeprefix("import importlib\n").replace(
    "def colwise_config(", "import importlib\n\ndef colwise_config(")

def collect(root, pe):
    reach = e.route_reachability(root, e.PE_FILES[pe], e.ROUTE_ROOTS[pe])
    reach = e.resolve_manifest_conditions(pe, reach, manifest["pes"][pe])
    if hasattr(e, "resolved_inventory"):
        rows = e.resolved_inventory(root, pe, rel, reach)
    else:
        rows = [e.resolve_candidate_semantics(replace(c, route_status=reach.get(
            c.enclosing_function, "UNREACHABLE_STATIC"))) for c in e.inventory_file(root, pe, rel)]
    return Counter((r.kind, r.symbol, r.role, r.transition, r.route_status, r.status) for r in rows)

errors = []
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for f in set().union(*e.PE_FILES.values()):
        (root / f).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(titan / f, root / f)
    for pe in e.PE_FILES:
        for name, text in variants.items():
            compile(text, rel, "exec")
            (root / rel).write_text(text, encoding="utf8")
            result = collect(root, pe)
            if name == "original":
                baseline = result
                assert baseline.total() == 12
            delta = (baseline-result).total()
            print(pe, name, result.total(), "missing:", delta)
            if result != baseline:
                errors.append((pe,name))
        changed = source.replace("return ShardingConfig(", "return OtherConfig(", 1)
        (root / rel).write_text(changed, encoding="utf8")
        assert collect(root, pe) != baseline, "negative control ignored"
if errors:
    raise SystemExit(str(errors))

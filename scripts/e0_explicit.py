"""Bounded static analysis of explicit functional collectives. Never imports inspected code."""
import ast
from collections import defaultdict

FC = "torch.distributed._functional_collectives"
SIGNATURES = {
    FC+".all_to_all_single": ("input", "output_split_sizes", "input_split_sizes", "group"),
    FC+".all_reduce": ("self", "reduceOp", "group"),
    FC+".broadcast": ("self", "src", "group"),
    FC+".reduce_scatter_tensor": ("self", "reduceOp", "scatter_dim", "group"),
    "spmd_types.all_to_all": ("input", "group", "src", "dst", "output_split_sizes", "input_split_sizes"),
}
PREDICATES = {"torch.compiler.is_compiling", "torch.compiler._is_non_strict_tracing",
              "torchtitan.distributed.utils.get_spmd_backend"}


class Review(ValueError):
    pass


class Fork(Exception):
    pass


class Return(Exception):
    pass


def bind(names, args, kwargs, optional=()):
    if len(args) > len(names):
        raise Review("too many arguments")
    bound = dict(zip(names, args))
    for k, v in kwargs:
        if k not in names or k in bound:
            raise Review("unresolved or repeated keyword")
        bound[k] = v
    for name in optional:
        bound.setdefault(name, None)
    if len(bound) != len(names):
        raise Review("missing argument")
    return [bound[name] for name in names]


class Reader:
    def __init__(self, tree, decisions):
        self.tree = tree
        self.decisions = decisions
        self.groups = defaultdict(list)
        self.stack = []
        self.remaining = 4096
        self.symbols = {}
        self.defs = {}
        self.global_bindings = set()
        for s in tree.body:
            if isinstance(s, (ast.ImportFrom, ast.Import)):
                for item in s.names:
                    if isinstance(s, ast.ImportFrom):
                        path = (s.module or "") + "." + item.name
                        name = item.asname or item.name
                    else:
                        path = item.name if item.asname else item.name.split(".")[0]
                        name = item.asname or path
                    if name in self.symbols:
                        self.global_bindings.add(name)
                    self.symbols[name] = path
            elif isinstance(s, ast.FunctionDef):
                if s.name in self.defs:
                    self.global_bindings.add(s.name)
                self.defs[s.name] = s
            elif isinstance(s, (ast.Assign, ast.AnnAssign)):
                self.global_bindings.update(n.id for n in ast.walk(s)
                                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))

    def resolve(self, node, env):
        if isinstance(node, ast.Name):
            if node.id in env or node.id in self.global_bindings:
                raise Review("shadowed call: " + node.id)
            return self.symbols.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return self.resolve(node.value, env) + "." + node.attr
        if isinstance(node, ast.Call) and self.resolve(node.func, env) == "importlib.import_module":
            if len(node.args)==1 and not node.keywords and isinstance(node.args[0], ast.Constant):
                if node.args[0].value == FC:
                    return FC
        raise Review("unresolved callee")

    def value(self, node, env):
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise Review("unknown input " + node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            return ("sequence", tuple(self.value(a, env) for a in node.elts))
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in self.symbols:
                return ("import", self.resolve(node, env))
            return ("attr", self.value(node.value, env), node.attr)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            val = self.value(node.operand, env)
            if type(val) is int:
                return -val
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "view" and not node.keywords:
                return ("view", self.value(node.func.value, env),
                        tuple(self.value(a, env) for a in node.args))
            target = self.resolve(node.func, env)
            args = [self.value(a, env) for a in node.args]
            kwargs = [(k.arg, self.value(k.value, env)) for k in node.keywords]
            if target in self.defs and target in self.symbols:
                raise Review("ambiguous target")
            if target in self.defs:
                return self.invoke(self.defs[target], args, kwargs)
            if target in PREDICATES and not args and not kwargs:
                return ("predicate", target)
            if target in SIGNATURES:
                names = SIGNATURES[target]
                values = bind(names, args, kwargs, names[-2:] if target.startswith("spmd_types.") else ())
                group = values.pop(names.index("group"))
                events = self.groups[group]
                events.append((target, tuple(values)))
                return ("result", group, len(events)-1)
            raise Review("unsupported call: " + target)
        if isinstance(node, ast.BoolOp):
            # Short-circuiting may skip effects. Allow only known pure predicates.
            for c in ast.walk(node):
                if isinstance(c,ast.Call) and self.resolve(c.func,env) not in PREDICATES:
                    raise Review("short-circuit with possible effects")
            return (type(node.op).__name__, tuple(self.value(v, env) for v in node.values))
        if isinstance(node, ast.Compare) and len(node.ops)==1:
            return (type(node.ops[0]).__name__, self.value(node.left, env),
                    self.value(node.comparators[0], env))
        raise Review("unsupported expression: "+type(node).__name__)

    def block(self, body, env):
        for s in body:
            self.remaining -= 1
            if self.remaining < 0:
                raise Review("statement budget")
            if isinstance(s, ast.Return):
                raise Return(self.value(s.value, env))
            elif isinstance(s, ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0], ast.Name):
                env[s.targets[0].id] = self.value(s.value, env)
            elif isinstance(s, ast.Expr):
                self.value(s.value, env)
            elif isinstance(s, ast.If):
                key = self.value(s.test, env)
                if type(key) in (bool,int):
                    decision = bool(key)
                elif key in self.decisions:
                    decision = self.decisions[key]
                else:
                    raise Fork(key)
                self.block(s.body if decision else s.orelse, env)
            elif isinstance(s, ast.For) and isinstance(s.target, ast.Name):
                it = s.iter
                if not (isinstance(it, ast.Call) and self.resolve(it.func,env)=="range"
                        and not it.keywords and 1<=len(it.args)<=3 and "range" not in self.defs):
                    raise Review("unknown iterator")
                bounds = [self.value(a,env) for a in it.args]
                if not all(type(v) is int for v in bounds):
                    raise Review("symbolic loop")
                seq = range(*bounds)
                if len(seq)>64:
                    raise Review("loop limit")
                for i in seq:
                    env[s.target.id] = i
                    self.block(s.body,env)
                self.block(s.orelse,env)
            elif isinstance(s, ast.Assert) and not any(isinstance(n,ast.Call) for n in ast.walk(s)):
                continue
            elif not isinstance(s, ast.Pass):
                raise Review("unsupported statement: "+type(s).__name__)

    def invoke(self, fn, args, kwargs):
        a = fn.args
        if (fn in self.stack or len(self.stack)>=16 or fn.decorator_list or a.vararg or
                a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs):
            raise Review("unsupported function signature or recursion")
        names = [p.arg for p in a.args]
        env = dict(zip(names,bind(names,args,kwargs)))
        self.stack.append(fn)
        try:
            self.block(fn.body,env)
        except Return as r:
            return r.args[0]
        finally:
            self.stack.pop()

    def run(self, entry):
        matches = [f for f in ast.walk(self.tree) if isinstance(f, ast.FunctionDef) and f.name == entry]
        if len(matches)!=1:
            raise Review("entry missing or ambiguous: "+entry)
        fn = matches[0]
        self.invoke(fn,[("input", i) for i in range(len(fn.args.args))],[])
        return ("events", tuple(sorted(((g,tuple(v)) for g,v in self.groups.items()),key=repr)))


def analyze(source, entry="step"):
    """Build a bounded decision tree. An unsupported arm invalidates the whole comparison."""
    tree = ast.parse(source) if isinstance(source,str) else source
    def walk(decisions):
        reader = Reader(tree, decisions)
        try:
            return reader.run(entry)
        except Fork as fork:
            if len(decisions)>=5:
                raise Review("branch limit")
            key = fork.args[0]
            a,b = [walk({**decisions,key:d}) for d in (True,False)]
            return a if a==b else ("if",key,a,b)
    try:
        return {"status":"ok","plan":walk({})}
    except (ValueError, OverflowError, RecursionError) as error:
        return {"status":"review","reason":str(error)}


def compare(left,right):
    if left["status"]!="ok" or right["status"]!="ok":
        return "review"
    return "stable" if left["plan"]==right["plan"] else "detected"

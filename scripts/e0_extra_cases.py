"""Separate structural fixtures. No use of the original mutation renderer or trace oracle."""
import random


def cases():
    rng = random.Random(731924)
    for i in range(100):
        g, h = rng.sample(range(10000), 2)
        n = rng.randrange(2, 8)
        header = ("from torch.distributed._functional_collectives import all_reduce as ar, broadcast as bc\n"
                  "def step(x, y, flag):\n")
        def program(*lines):
            return header + "".join("    " + line + "\n" for line in lines)
        a = f"u = ar(x, 'sum', 'g{g}')"
        b = f"v = bc(y, 0, 'g{h}')"
        same = b.replace(f"g{h}", f"g{g}")
        update = f"x = ar(x, 'sum', 'g{g}')"
        many = program(*([update] * n))
        loop = program(f"for j in range({n}):", "    " + update)
        branch = program("if flag:", "    " + a, "else:", "    " + b)
        pair = program(a,b)
        yield "independent_groups", "stable", pair, program(b,a)
        yield "bounded_unroll", "stable", many, loop
        yield "dead_branch", "stable", pair, program("if False:", "    "+b, a,b)
        yield "same_branches", "stable", program(a), program("if flag:", "    "+a, "else:", "    "+a)
        yield "inline_arg", "stable", program(a), program("z = x", a.replace("ar(x", "ar(z"))
        yield "one_arm_changed", "detected", branch, program("if flag:", "    "+a, "else:", "    "+same)
        yield "swapped_arms", "detected", branch, program("if flag:", "    "+b, "else:", "    "+a)
        yield "same_group_order", "detected", program(a,same), program(same,a)
        yield "producer_rewired", "detected", pair, program(a,b.replace("bc(y", "bc(u"))
        yield "loop_count", "detected", loop, program(f"for j in range({n+1}):", "    "+update)
        yield "unknown_loop", "review", pair, program("for j in range(flag):", "    "+a,b)
        yield "unknown_callee", "review", pair, program(a, "v = opaque(y)")

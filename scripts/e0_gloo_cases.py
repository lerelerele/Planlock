"""Known fixtures for the real CPU/Gloo cross-check."""
from torch.distributed._functional_collectives import (
    all_reduce, all_to_all_single, broadcast, reduce_scatter_tensor,
)


def reduce(x, group):
    return all_reduce(x, "sum", group)


def twice(x, group):
    for i in range(2):
        x = all_reduce(x, "sum", group)
    return x


def send(x, group):
    return broadcast(x, 0, group)


def exchange(x, group):
    return all_to_all_single(x, [2, 2], [2, 2], group)


def scatter(x, group):
    return reduce_scatter_tensor(x, "sum", 0, group)


def send_then_reduce(x, group):
    y = broadcast(x, 0, group)
    return all_reduce(y, "sum", group)


def reduce_then_send(x, group):
    y = all_reduce(x, "sum", group)
    return broadcast(y, 0, group)


def exchange_then_reduce(x, group):
    y = all_to_all_single(x, [2, 2], [2, 2], group)
    return all_reduce(y, "sum", group)

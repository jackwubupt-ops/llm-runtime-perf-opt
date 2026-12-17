"""Two expert-parallel forward paths, adapted from the course examples.

All ranks must use the same expert count, top-k and feature width. Global
experts are partitioned into contiguous equally sized blocks. Negative
expert IDs denote masked slots. No capacity dropping or backward pass.
"""
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Route:
    slots: torch.Tensor          # sorted assignments -> original flattened (t, k)
    order: torch.Tensor          # expert-major rows -> rank-major rows
    send: list[int]
    recv: list[int]
    counts: torch.Tensor         # valid rows per local expert
    shape: tuple
    padded: bool


def exchange(x, send=None, recv=None):
    rows = x.shape[0] if recv is None else sum(recv)
    y = x.new_empty((rows, *x.shape[1:]))
    dist.all_to_all_single(y, x.contiguous(), output_split_sizes=recv,
                           input_split_sizes=send)
    return y


def dispatch(x, indices, experts, *, baseline=False):
    world = dist.get_world_size()
    if experts <= 0 or experts % world:
        raise ValueError("experts must be positive and divisible by world size")
    if x.ndim != 2 or indices.ndim != 2 or indices.size(0) != x.size(0):
        raise ValueError("expected x[T,H] and indices[T,K]")
    if indices.dtype not in (torch.int32, torch.int64) or indices.device != x.device:
        raise ValueError("routing IDs must be integers on the input device")
    local = experts // world
    t, k = indices.shape
    flat = indices.reshape(-1).long()
    if k == 0 or (flat >= experts).any():
        raise ValueError("invalid expert index or empty top-k")

    if baseline:
        # Course baseline: enumerate (token, slot), then group by expert.
        groups = [[] for _ in range(experts)]
        for slot, expert in enumerate(flat.tolist()):
            if expert >= 0:
                groups[expert].append(slot)
        counts = torch.tensor([len(g) for g in groups], device=x.device,
                              dtype=torch.int32)
        slots = torch.tensor([s for g in groups for s in g], device=x.device,
                             dtype=torch.long)
    else:
        valid = torch.where(flat >= 0)[0]
        ids = flat[valid]
        counts = torch.bincount(ids, minlength=experts).int()
        slots = valid[torch.argsort(ids, stable=True)]

    send = counts.view(world, local).sum(1, dtype=torch.int32)
    # Only the baseline communicates per-rank totals separately.
    if baseline:
        recv = exchange(send)
    incoming = exchange(counts).view(world, local)
    if not baseline:
        recv = incoming.sum(1)
    send, recv = send.tolist(), recv.tolist()
    features = exchange(x[slots // k], send, recv)
    local_counts = incoming.sum(0)
    # Within each peer segment, rows are already ordered by local expert.
    labels = torch.arange(local, device=x.device).repeat(world)
    labels = torch.repeat_interleave(labels, incoming.reshape(-1).long(),
                                     output_size=features.size(0))
    order = torch.argsort(labels, stable=True)
    packed = features[order]
    ctx = Route(slots, order, send, recv, local_counts, (t, k), baseline)
    if not baseline:
        return packed, ctx

    # Retain the original padded interface. Allow repeated expert IDs.
    capacity = max(world * t, int(local_counts.max()))
    out = x.new_zeros((local, capacity, x.size(1)))
    for e, chunk in enumerate(packed.split(local_counts.tolist())):
        out[e, :chunk.size(0)] = chunk
    return out, ctx


def forward_experts(buf, ctx, fn):
    """fn(global_expert_id, valid_rows) must preserve shape and dtype."""
    sizes = ctx.counts.tolist()
    first = dist.get_rank() * len(sizes)
    chunks = ([buf[i, :n] for i, n in enumerate(sizes)] if ctx.padded
              else buf.split(sizes))
    result = torch.zeros_like(buf)
    offset = 0
    for i, chunk in enumerate(chunks):
        n = chunk.size(0)
        if n:
            target = result[i, :n] if ctx.padded else result[offset:offset+n]
            target.copy_(fn(first + i, chunk))
        offset += n
    return result


def combine(outputs, ctx, weights):
    if tuple(weights.shape) != ctx.shape:
        raise ValueError("routing weights must match the original top-k shape")
    if ctx.padded:
        outputs = torch.cat([outputs[e, :n] for e, n in enumerate(ctx.counts.tolist())])
    # Inverse permutation 1: expert-major -> source-major.
    rank_major = torch.empty_like(outputs)
    rank_major[ctx.order] = outputs
    back = ctx.send
    if ctx.padded:
        back = exchange(torch.tensor(ctx.recv, device=outputs.device,
                                     dtype=torch.int32)).tolist()
    received = exchange(rank_major, ctx.recv, back)
    # Inverse permutation 2: restore each (token, slot), including masked holes.
    t, k = ctx.shape
    rows = received.new_zeros((t * k, outputs.size(-1)))
    rows[ctx.slots] = received
    return (rows.view(t, k, outputs.size(-1)).float()
            * weights.float().unsqueeze(-1)).sum(1).to(outputs.dtype)

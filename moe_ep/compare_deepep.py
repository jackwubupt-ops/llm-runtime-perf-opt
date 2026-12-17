"""Legacy DeepEP Buffer API comparison. Requires compatible multi-GPU hardware."""
import argparse
import os

import torch
import torch.distributed as dist

from routing import dispatch, forward_experts, combine


def apply(expert, rows, signed):
    # Identity reproduces the original control. Sign changes expose misrouting.
    return -rows if signed and expert % 2 else rows


def canonical(rows):
    # Columns 0 and 1 carry the source rank and token ID, exact in the test range.
    key = rows[:, 0].abs().long() * 256 + rows[:, 1].abs().long()
    return rows[key.argsort()]


@torch.no_grad()
def compare(args, buffer):
    rank, world = dist.get_rank(), dist.get_world_size()
    local = args.experts // world
    torch.manual_seed(rank)
    t = 256
    x = torch.randn(t, args.hidden, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = rank
    x[:, 1] = torch.arange(t, device="cuda")
    scores = torch.randn(t, args.experts, device="cuda")
    values, ids = scores.topk(2, dim=1)
    weights = values.softmax(1) if args.signed else torch.full_like(values, 0.5)

    # The legacy API defaults to a synchronous handoff on the current stream.
    rx, counts, handle, _, _ = buffer.low_latency_dispatch(
        x, ids, t, args.experts, use_fp8=False)
    sizes = counts.tolist()
    deep_y = torch.zeros_like(rx)
    for i, n in enumerate(sizes):
        deep_y[i, :n] = apply(rank * local + i, rx[i, :n], args.signed)
    deep_final, *_ = buffer.low_latency_combine(deep_y, ids, weights, handle)

    reports = []
    for baseline in (True, False):
        buf, route = dispatch(x, ids, args.experts, baseline=baseline)
        y = forward_experts(buf, route, lambda e, z: apply(e, z, args.signed))
        final = combine(y, route, weights)
        reports.append((route, buf, y, final))

    # Finish communication before running rank-local assertions.
    torch.cuda.synchronize()
    for name, (ctx, buf, y, final) in zip(("baseline", "optimized"), reports):
        if sizes != ctx.counts.tolist():
            raise AssertionError(f"rank={rank} {name} expert counts differ")
        for a, b in ((rx, buf), (deep_y, y)):
            parts = ([b[i, :n] for i, n in enumerate(sizes)] if ctx.padded
                     else b.split(sizes))
            for i, n in enumerate(sizes):
                if n:
                    torch.testing.assert_close(canonical(a[i, :n]), canonical(parts[i]),
                                               rtol=0, atol=0)
        delta = (deep_final.float() - final.float()).abs().max()
        rel = delta / deep_final.float().abs().max().clamp_min(1e-12)
        print(f"rank={rank} {name} max_abs={delta.item()} relative_max={rel.item()}")
        if not rel.item() <= 1e-2:
            raise AssertionError(f"{name} combine comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--signed", action="store_true")
    args = parser.parse_args()
    import deep_ep

    if not hasattr(getattr(deep_ep, "Buffer", None), "low_latency_dispatch"):
        raise RuntimeError("This example needs the legacy deep_ep.Buffer low-latency API")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        world = dist.get_world_size()
        if world < 2 or world > 256 or args.experts % world or args.experts < 2:
            raise ValueError("use 2..256 ranks and an even partition of experts")
        size = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            256, args.hidden, world, args.experts)
        buffer = deep_ep.Buffer(dist.group.WORLD, num_rdma_bytes=size,
                                low_latency_mode=True, num_qps_per_rank=args.experts // world)
        try:
            compare(args, buffer)
        finally:
            del buffer
    finally:
        dist.destroy_process_group()

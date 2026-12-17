"""Launch with torchrun, or run directly for a local Gloo smoke test."""
import argparse
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from routing import dispatch, forward_experts, combine


def expert(e, rows):
    # A distinct transform for each expert catches swapped destinations.
    return rows * (e + 1) + e


def reference(x, ids, weights):
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(x.size(0)):
        for j, e in enumerate(ids[t].tolist()):
            if e >= 0:
                out[t] += expert(e, x[t]).float() * weights[t, j]
    return out.to(x.dtype)


@torch.no_grad()
def check(device):
    rank, world = dist.get_rank(), dist.get_world_size()
    experts = world * 2
    torch.manual_seed(171 + rank)
    t = 11
    x = torch.randn(t, 16, device=device)
    weights = torch.randn(t, 2, device=device).softmax(1)
    ids = torch.randn(t, experts, device=device).topk(2).indices
    holes = ids.clone()
    holes[::2, 0] = -1
    cases = {"topk": ids, "masked": holes, "hotspot": ids * 0,
             "empty": torch.full_like(ids, -1),
             "one_source": ids if rank == 0 else ids * 0 - 1}
    for name, idx in cases.items():
        expected = reference(x, idx, weights)
        for baseline in (True, False):
            with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as op:
                buf, ctx = dispatch(x, idx, experts, baseline=baseline)
                assert op.call_count == (3 if baseline else 2)
                y = forward_experts(buf, ctx, expert)
                out = combine(y, ctx, weights)
                assert op.call_count == (5 if baseline else 3)
            torch.testing.assert_close(out, expected)
        if rank == 0:
            print(name, "OK", flush=True)


def worker(rank, world, method, backend):
    torch.set_num_threads(1)
    device = "cuda" if backend == "nccl" else "cpu"
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend, init_method=method, rank=rank, world_size=world)
    try:
        check(device)
        dist.barrier()
        if rank == 0:
            print(f"PASS {backend} world={world}, 5 cases, 2 paths, 5 vs 3 calls")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args()
    if "RANK" in os.environ:
        worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]),
               "env://", args.backend)
    elif args.backend == "gloo":
        with tempfile.TemporaryDirectory() as tmp:
            uri = (Path(tmp).resolve() / "store").as_uri()
            mp.spawn(worker, args=(2, uri, "gloo"), nprocs=2)
    else:
        parser.error("use torchrun to launch NCCL")

"""Overlap speculative decoding (MTP=1): assume-all-accept D2H + Draft overlap."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from .kv_cache import StaticKVCache
from .models import CausalLM, SpecModelConfig
from .serial_engine import SpecDecodeResult, _simulate_cpu_metadata_work


class OverlapSpeculativeEngine:
    """Optimistic-verify MTP=1 engine overlapping Verify/Process D2H with Draft Forward.

    Key idea (breaking the Verify -> Draft serial dependency):
      1. After Target Forward outputs `(T5, T6')`, immediately queue async pinned
         D2H of `(T5, T5', T6')` on `transfer_stream` and record `verify_event`.
         CPU does NOT stall!
      2. Assume all draft tokens are accepted and immediately dispatch Draft Forward
         on `compute_stream` with `q_seq = 2` (`[T5, T6']`):
           - Position 0 (`T5`, causal) yields `T6''` (valid if T5 != T5')
           - Position 1 (`T6'`, causal) yields `T7'` (valid if T5 == T5')
      3. WHILE Draft Forward runs on GPU, CPU waits on `verify_event.synchronize()`
         and executes `process_result` (accept check, token emission, metadata
         update, and KV-cache rollback bookkeeping) completely overlapped with GPU!
      4. For rejected requests (`T5 != T5'`), roll back 1 slot in Target KV Cache
         (dropping `T5'`) AND 1 slot in Draft KV Cache (dropping `T6'`), and select
         `(T5, T6'')` for the next step. Output is 100% mathematically equivalent
         to the serial engine.
    """

    def __init__(
        self,
        target: CausalLM,
        draft: CausalLM,
        cfg: SpecModelConfig,
        device: str = "cuda",
        cpu_bookkeeping_iters: int = 120,
        use_cudagraph: bool = False,
    ):
        self.target = target
        self.draft = draft
        self.cfg = cfg
        self.device = torch.device(device)
        self.cpu_bookkeeping_iters = cpu_bookkeeping_iters
        self.use_cudagraph = use_cudagraph
        self.transfer_stream = torch.cuda.Stream(device=self.device)
        self._cached_state: Dict[int, Dict[str, object]] = {}

    def prepare(self, bsz: int) -> None:
        """Pre-allocate KV caches, pinned buffers, and optional CUDA Graphs for `bsz`."""
        if bsz in self._cached_state:
            return
        device = self.device
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        max_k = self.cfg.max_seq_len

        target_kv = StaticKVCache(
            self.cfg.target_layers, bsz, self.cfg.num_heads,
            max_k, head_dim, self.cfg.dtype, device,
        )
        draft_kv = StaticKVCache(
            self.cfg.draft_layers, bsz, self.cfg.num_heads,
            max_k, head_dim, self.cfg.dtype, device,
        )

        # Pre-allocated double-buffered pinned host buffers (zero hot-path cudaHostAlloc)
        verify_d2h_pinned = torch.empty((3, bsz), dtype=torch.int64, pin_memory=True)
        meta_h2d_pinned = torch.empty((2, 2, bsz), dtype=torch.int64, pin_memory=True)
        accept_h2d_pinned = torch.empty((2, bsz), dtype=torch.bool, pin_memory=True)

        t_in = torch.zeros((bsz, 2), dtype=torch.int64, device=device)
        t_pos_gpu = torch.zeros(bsz, dtype=torch.int64, device=device)
        d_pos_gpu = torch.zeros(bsz, dtype=torch.int64, device=device)
        accept_mask_gpu = torch.zeros(bsz, dtype=torch.bool, device=device)

        graphs = None
        if self.use_cudagraph:
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    t_out_w = self.target(t_in, target_kv, t_pos_gpu, max_k_len=max_k)
                    self.draft(t_out_w, draft_kv, d_pos_gpu, max_k_len=max_k)
            torch.cuda.current_stream(device).wait_stream(s)

            g_target = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_target):
                # Target outputs [B, 2] = [t5, t6_cand] directly into static t_out buffer!
                t_out_static = self.target(t_in, target_kv, t_pos_gpu, max_k_len=max_k)

            # Optimistic Draft takes Target's output [t5, t6_cand] directly with ZERO copy!
            g_draft = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_draft):
                d_out_static = self.draft(t_out_static, draft_kv, d_pos_gpu, max_k_len=max_k)

            target_kv.reset()
            draft_kv.reset()
            graphs = {
                "g_target": g_target,
                "t_out": t_out_static,
                "g_draft": g_draft,
                "d_out": d_out_static,
            }

        self._cached_state[bsz] = {
            "target_kv": target_kv,
            "draft_kv": draft_kv,
            "verify_d2h_pinned": verify_d2h_pinned,
            "meta_h2d_pinned": meta_h2d_pinned,
            "accept_h2d_pinned": accept_h2d_pinned,
            "t_in": t_in,
            "t_pos_gpu": t_pos_gpu,
            "d_pos_gpu": d_pos_gpu,
            "accept_mask_gpu": accept_mask_gpu,
            "graphs": graphs,
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        num_decode_steps: int,
    ) -> SpecDecodeResult:
        bsz, prompt_len = prompt_ids.shape
        device = self.device
        compute_stream = torch.cuda.current_stream(device)
        transfer_stream = self.transfer_stream

        self.prepare(bsz)
        st = self._cached_state[bsz]
        target_kv: StaticKVCache = st["target_kv"]  # type: ignore[assignment]
        draft_kv: StaticKVCache = st["draft_kv"]  # type: ignore[assignment]
        verify_d2h_pinned: torch.Tensor = st["verify_d2h_pinned"]  # type: ignore[assignment]
        meta_h2d_pinned: torch.Tensor = st["meta_h2d_pinned"]  # type: ignore[assignment]
        accept_h2d_pinned: torch.Tensor = st["accept_h2d_pinned"]  # type: ignore[assignment]
        t_in: torch.Tensor = st["t_in"]  # type: ignore[assignment]
        t_pos_gpu: torch.Tensor = st["t_pos_gpu"]  # type: ignore[assignment]
        d_pos_gpu: torch.Tensor = st["d_pos_gpu"]  # type: ignore[assignment]
        accept_mask_gpu: torch.Tensor = st["accept_mask_gpu"]  # type: ignore[assignment]
        graphs = st["graphs"]

        target_kv.reset()
        draft_kv.reset()

        target_done_event = torch.cuda.Event()
        verify_d2h_event = torch.cuda.Event()

        # ---- Prefill (P-node) ----
        prompt_gpu = prompt_ids.to(device)
        zero_pos = torch.zeros(bsz, dtype=torch.int64, device=device)
        target_prefill_out = self.target(prompt_gpu, target_kv, zero_pos, max_k_len=prompt_len)
        t_first = target_prefill_out[:, -1]
        target_kv.advance_cpu_lens(prompt_len)

        draft_prefill_in = torch.cat([prompt_gpu, t_first.unsqueeze(1)], dim=1)
        draft_prefill_out = self.draft(
            draft_prefill_in, draft_kv, zero_pos, max_k_len=prompt_len + 1
        )
        draft_token = draft_prefill_out[:, -1]
        draft_kv.advance_cpu_lens(prompt_len + 1)

        last_confirmed = t_first
        generated: List[List[int]] = [[int(t_first[b].item())] for b in range(bsz)]
        total_accepted = 0

        # ---- Decode loop (D-node, Overlap) ----
        for step in range(num_decode_steps):
            slot = step & 1
            # Prepare target & optimistic draft positions from CPU-side metadata (zero D2H!)
            meta_h2d_pinned[slot, 0].copy_(torch.tensor(target_kv.kv_lens_cpu, dtype=torch.int64))
            meta_h2d_pinned[slot, 1].copy_(torch.tensor(draft_kv.kv_lens_cpu, dtype=torch.int64))
            t_pos_gpu.copy_(meta_h2d_pinned[slot, 0], non_blocking=True)
            d_pos_gpu.copy_(meta_h2d_pinned[slot, 1], non_blocking=True)

            # Step 1: Target forward on compute_stream (q_seq = 2: [T_t, T'_{t+1}])
            if graphs is not None:
                t_in[:, 0].copy_(last_confirmed)
                t_in[:, 1].copy_(draft_token)
                graphs["g_target"].replay()  # type: ignore[index, union-attr]
                t_out: torch.Tensor = graphs["t_out"]  # type: ignore[index, assignment]
            else:
                target_in = torch.stack([last_confirmed, draft_token], dim=1)
                t_max_k = target_kv.max_cpu_len + 2
                t_out = self.target(target_in, target_kv, t_pos_gpu, max_k_len=t_max_k)
            t5 = t_out[:, 0]
            t6_cand = t_out[:, 1]

            # Pack verify payload on GPU and signal transfer_stream
            verify_pack_gpu = torch.stack([t5, draft_token, t6_cand], dim=0)  # [3, B]
            target_done_event.record(compute_stream)

            # Step 2 (Async, transfer_stream): non-blocking pinned D2H for verify + process_result
            with torch.cuda.stream(transfer_stream):
                transfer_stream.wait_event(target_done_event)
                verify_pack_gpu.record_stream(transfer_stream)
                verify_d2h_pinned.copy_(verify_pack_gpu, non_blocking=True)
                verify_d2h_event.record(transfer_stream)

            # Step 3 (Optimistic Draft on compute_stream — OVERLAPPED with Step 2 & Step 4!):
            if graphs is not None:
                graphs["g_draft"].replay()  # type: ignore[index, union-attr]
                d_out: torch.Tensor = graphs["d_out"]  # type: ignore[index, assignment]
            else:
                d_max_k = draft_kv.max_cpu_len + 2
                d_out = self.draft(t_out, draft_kv, d_pos_gpu, max_k_len=d_max_k)
            t6_reject_draft = d_out[:, 0]
            t7_accept_draft = d_out[:, 1]

            # Step 4 (CPU, OVERLAPPED while GPU runs Draft Forward):
            # Wait for async verify D2H only — NOT for draft_forward!
            verify_d2h_event.synchronize()
            t5_cpu = verify_d2h_pinned[0].tolist()
            t5_draft_cpu = verify_d2h_pinned[1].tolist()
            t6_cand_cpu = verify_d2h_pinned[2].tolist()

            _simulate_cpu_metadata_work(bsz, self.cpu_bookkeeping_iters)

            accepted_list: List[bool] = []
            for b in range(bsz):
                acc = t5_cpu[b] == t5_draft_cpu[b]
                accepted_list.append(acc)
                if acc:
                    total_accepted += 1
                    generated[b].append(t5_cpu[b])
                    generated[b].append(t6_cand_cpu[b])
                    target_kv.kv_lens_cpu[b] += 2
                    draft_kv.kv_lens_cpu[b] += 2
                else:
                    generated[b].append(t5_cpu[b])
                    # Rollback 1 rejected Target KV slot (T5') AND 1 speculative Draft KV slot (T6')
                    target_kv.kv_lens_cpu[b] += 1
                    draft_kv.kv_lens_cpu[b] += 1

            # Step 5: Async H2D of accept mask + GPU-side token selection for next step
            accept_h2d_pinned[slot].copy_(torch.tensor(accepted_list, dtype=torch.bool))
            accept_mask_gpu.copy_(accept_h2d_pinned[slot], non_blocking=True)
            last_confirmed = torch.where(accept_mask_gpu, t6_cand, t5)
            draft_token = torch.where(accept_mask_gpu, t7_accept_draft, t6_reject_draft)

        return SpecDecodeResult(
            generated_tokens=generated,
            total_accepted=total_accepted,
            total_steps=num_decode_steps,
            target_kv_lens=list(target_kv.kv_lens_cpu),
            draft_kv_lens=list(draft_kv.kv_lens_cpu),
        )

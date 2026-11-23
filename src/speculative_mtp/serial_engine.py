"""Baseline serial speculative decoding (MTP=1): Verify -> Process -> Prepare -> Draft."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from .kv_cache import StaticKVCache
from .models import CausalLM, SpecModelConfig


@dataclass
class SpecDecodeResult:
    generated_tokens: List[List[int]]
    total_accepted: int
    total_steps: int
    target_kv_lens: List[int]
    draft_kv_lens: List[int]


def _simulate_cpu_metadata_work(num_reqs: int, repeat: int = 200) -> int:
    """Representative CPU scheduler bookkeeping (KV free-list, detokenize/EOS, slot table)."""
    acc = 0
    for r in range(num_reqs):
        for i in range(repeat):
            acc = (acc + (r + 1) * (i + 3)) & 0xFFFF
    return acc


class SerialSpeculativeEngine:
    """Original serial MTP=1 execution timeline (CPU & GPU serialized at verify).

    Timeline per decode step:
      1. Target forward (`q_seq=2`: [T_t, T'_{t+1}]) -> outputs (T_{t+1}, T'_{t+2})
      2. Verify + sync D2H: copy (T_{t+1}, T'_{t+1}, T'_{t+2}) to CPU (STALLS GPU!)
      3. Process result on CPU: check accept, emit tokens, free rejected Target KV
      4. Prepare draft input on CPU + sync H2D metadata
      5. Draft forward (`seq=1` if all rejected, `seq=2` for accepted requests)
      6. Prepare verify input on CPU + sync H2D metadata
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
        self._cached_state: dict[int, tuple[StaticKVCache, StaticKVCache, dict[str, object] | None]] = {}

    def prepare(self, bsz: int) -> None:
        """Pre-allocate KV caches and (if enabled) capture CUDA Graphs once for `bsz`."""
        if bsz in self._cached_state:
            return
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        target_kv = StaticKVCache(
            self.cfg.target_layers, bsz, self.cfg.num_heads,
            self.cfg.max_seq_len, head_dim, self.cfg.dtype, self.device,
        )
        draft_kv = StaticKVCache(
            self.cfg.draft_layers, bsz, self.cfg.num_heads,
            self.cfg.max_seq_len, head_dim, self.cfg.dtype, self.device,
        )
        graphs = (
            self._capture_step_graphs(bsz, target_kv, draft_kv)
            if self.use_cudagraph
            else None
        )
        self._cached_state[bsz] = (target_kv, draft_kv, graphs)

    def _capture_step_graphs(
        self,
        bsz: int,
        target_kv: StaticKVCache,
        draft_kv: StaticKVCache,
    ) -> dict[str, object]:
        """Capture fixed-shape Target (seq=2) and Draft (seq=1 & seq=2) CUDA Graphs."""
        device = self.device
        max_k = self.cfg.max_seq_len

        t_in = torch.zeros((bsz, 2), dtype=torch.int64, device=device)
        t_pos = torch.zeros(bsz, dtype=torch.int64, device=device)
        d2_in = torch.zeros((bsz, 2), dtype=torch.int64, device=device)
        d1_in = torch.zeros((bsz, 1), dtype=torch.int64, device=device)
        d_pos = torch.zeros(bsz, dtype=torch.int64, device=device)

        # Warmup on a side stream before capture (PyTorch CUDAGraph requirement)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self.target(t_in, target_kv, t_pos, max_k_len=max_k)
                self.draft(d2_in, draft_kv, d_pos, max_k_len=max_k)
                self.draft(d1_in, draft_kv, d_pos, max_k_len=max_k)
        torch.cuda.current_stream(device).wait_stream(s)

        g_target = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_target):
            t_out = self.target(t_in, target_kv, t_pos, max_k_len=max_k)

        g_draft2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_draft2):
            d2_out = self.draft(d2_in, draft_kv, d_pos, max_k_len=max_k)

        g_draft1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_draft1):
            d1_out = self.draft(d1_in, draft_kv, d_pos, max_k_len=max_k)

        target_kv.reset()
        draft_kv.reset()
        return {
            "g_target": g_target, "t_in": t_in, "t_pos": t_pos, "t_out": t_out,
            "g_draft2": g_draft2, "d2_in": d2_in, "d2_out": d2_out,
            "g_draft1": g_draft1, "d1_in": d1_in, "d1_out": d1_out,
            "d_pos": d_pos,
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        num_decode_steps: int,
    ) -> SpecDecodeResult:
        bsz = prompt_ids.shape[0]
        self.prepare(bsz)
        target_kv, draft_kv, graphs = self._cached_state[bsz]
        return self._run_with_caches(prompt_ids, num_decode_steps, target_kv, draft_kv, graphs)

    @torch.no_grad()
    def _run_with_caches(
        self,
        prompt_ids: torch.Tensor,
        num_decode_steps: int,
        target_kv: StaticKVCache,
        draft_kv: StaticKVCache,
        graphs: dict[str, object] | None,
    ) -> SpecDecodeResult:
        bsz, prompt_len = prompt_ids.shape
        device = self.device
        target_kv.reset()
        draft_kv.reset()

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

        # ---- Decode loop (D-node, Serial) ----
        for _ in range(num_decode_steps):
            # Step 1: Target forward on [last_confirmed, draft_token] (q_seq = 2)
            if graphs is not None:
                graphs["t_in"][:, 0].copy_(last_confirmed)  # type: ignore[index]
                graphs["t_in"][:, 1].copy_(draft_token)  # type: ignore[index]
                graphs["t_pos"].copy_(torch.tensor(target_kv.kv_lens_cpu, dtype=torch.int64))  # type: ignore[union-attr]
                graphs["g_target"].replay()  # type: ignore[union-attr]
                t_out = graphs["t_out"]  # type: ignore[assignment]
            else:
                target_in = torch.stack([last_confirmed, draft_token], dim=1)
                t_pos_gpu = torch.tensor(target_kv.kv_lens_cpu, dtype=torch.int64, device=device)
                t_max_k = target_kv.max_cpu_len + 2
                t_out = self.target(target_in, target_kv, t_pos_gpu, max_k_len=t_max_k)
            t5 = t_out[:, 0]  # type: ignore[index]
            t6_cand = t_out[:, 1]  # type: ignore[index]

            # Step 2: Verify (synchronous blocking D2H -> GPU bubble!)
            verify_pack_cpu = torch.stack([t5, draft_token, t6_cand], dim=0).to(
                "cpu", non_blocking=False
            )
            t5_cpu = verify_pack_cpu[0].tolist()
            t5_draft_cpu = verify_pack_cpu[1].tolist()
            t6_cand_cpu = verify_pack_cpu[2].tolist()

            # Step 3: Process result on CPU (check accept, emit tokens, free Target KV)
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
                else:
                    generated[b].append(t5_cpu[b])
                    target_kv.kv_lens_cpu[b] += 1

            # Step 4 & 5: Prepare draft input + Draft forward
            any_accepted = any(accepted_list)
            if graphs is not None:
                graphs["d_pos"].copy_(torch.tensor(draft_kv.kv_lens_cpu, dtype=torch.int64))  # type: ignore[union-attr]
                if any_accepted:
                    graphs["d2_in"][:, 0].copy_(t5)  # type: ignore[index]
                    graphs["d2_in"][:, 1].copy_(t6_cand)  # type: ignore[index]
                    graphs["g_draft2"].replay()  # type: ignore[union-attr]
                    d_out = graphs["d2_out"]  # type: ignore[assignment]
                    t6_reject_draft = d_out[:, 0]  # type: ignore[index]
                    t7_accept_draft = d_out[:, 1]  # type: ignore[index]
                else:
                    graphs["d1_in"][:, 0].copy_(t5)  # type: ignore[index]
                    graphs["g_draft1"].replay()  # type: ignore[union-attr]
                    d_out = graphs["d1_out"]  # type: ignore[assignment]
                    t6_reject_draft = d_out[:, 0]  # type: ignore[index]
                    t7_accept_draft = t6_reject_draft
            else:
                d_pos_gpu = torch.tensor(draft_kv.kv_lens_cpu, dtype=torch.int64, device=device)
                if any_accepted:
                    draft_in = torch.stack([t5, t6_cand], dim=1)
                    d_max_k = draft_kv.max_cpu_len + 2
                    d_out = self.draft(draft_in, draft_kv, d_pos_gpu, max_k_len=d_max_k)
                    t6_reject_draft = d_out[:, 0]
                    t7_accept_draft = d_out[:, 1]
                else:
                    draft_in = t5.unsqueeze(1)
                    d_max_k = draft_kv.max_cpu_len + 1
                    d_out = self.draft(draft_in, draft_kv, d_pos_gpu, max_k_len=d_max_k)
                    t6_reject_draft = d_out[:, 0]
                    t7_accept_draft = t6_reject_draft

            # Step 6: Prepare verify input (sync H2D accept mask)
            accept_mask = torch.tensor(accepted_list, dtype=torch.bool, device=device)
            last_confirmed = torch.where(accept_mask, t6_cand, t5)
            draft_token = torch.where(accept_mask, t7_accept_draft, t6_reject_draft)

            for b in range(bsz):
                draft_kv.kv_lens_cpu[b] += 2 if accepted_list[b] else 1

        return SpecDecodeResult(
            generated_tokens=generated,
            total_accepted=total_accepted,
            total_steps=num_decode_steps,
            target_kv_lens=list(target_kv.kv_lens_cpu),
            draft_kv_lens=list(draft_kv.kv_lens_cpu),
        )

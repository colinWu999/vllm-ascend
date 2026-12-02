# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from functools import cache

import torch

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.fused_recurrent_kda import fused_recurrent_kda_varlen
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8


@cache
@torch.inference_mode()
def supports_kda_cross_step_read(device: torch.device, state_dtype: torch.dtype) -> bool:
    """Check the active native kernel once during model loading, before graph capture."""
    # Slot 2 holds history from the previous step. With a one-token query the
    # old kernel rejects accepted=2 and leaves output slot 1 untouched. The
    # new kernel reads slot 2 through the two-column table and updates slot 1.
    qk = torch.ones((1, 1, 1, 128), dtype=torch.bfloat16, device=device)
    zeros = torch.zeros_like(qk)
    state = torch.zeros((3, 1, 128, 128), dtype=state_dtype, device=device)
    state[2].fill_(1)
    run_recurrent_kda(
        qk,
        qk,
        zeros,
        zeros,
        zeros[..., 0],
        state,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([[1, 2]], dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.float32, device=device),
        torch.zeros(128, dtype=torch.float32, device=device),
        lower_bound=-5.0,
        beta_is_preprocessed=False,
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32, device=device),
    )
    return state[1, 0, 0, 0].item() > 0


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
    *,
    use_triton=False,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    if use_triton:
        # Some native kernels bound accepted_prev by the current query length.
        # Adaptive budgets can shrink below that offset.
        return fused_recurrent_kda_varlen(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state,
            cu_seqlens,
            state_indices,
            num_accepted_tokens,
            a_log,
            dt_bias,
            lower_bound,
            out=output_buffer,
        )
    output = run_recurrent_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        cu_seqlens,
        state_indices,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        beta_is_preprocessed=False,
        num_accepted_tokens=num_accepted_tokens,
    )
    if output_buffer is not None:
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
):
    """Run prefill with CPU chunk descriptors prepared by the GDN builder."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    output, final_state = run_chunk_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta.float().sigmoid(),
        initial_state,
        cu_seqlens,
        metadata.chunk_indices_chunk64_host,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
    )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare a previous verification checkpoint for native recurrent KDA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _rebase_kda_state(
    state,
    starts,
    indices,
    accepted,
    native_accepted,
    page_stride,
    head_stride,
    index_stride,
    accepted_stride,
    pages,
    WIDTH: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    head = tl.program_id(1)
    length = tl.load(starts + req + 1) - tl.load(starts + req)
    previous = tl.load(accepted + req * accepted_stride)
    result = previous
    if (length > 0) & (previous > length) & (previous <= WIDTH):
        row = indices + req * index_stride
        src = tl.load(row + previous - 1).to(tl.int64)
        dst = tl.load(row).to(tl.int64)
        valid = (src > 0) & (src < pages) & (dst > 0) & (dst < pages)
        result = tl.where(valid, 1, 0).to(previous.dtype)
        if valid & (src != dst):
            # The first output slot is writable and the previous branch has
            # already been decided. Only its accepted checkpoint is needed.
            src_head = state + src * page_stride + head * head_stride
            dst_head = state + dst * page_stride + head * head_stride
            for start in range(0, HEAD_SIZE, BLOCK):
                offset = start + tl.arange(0, BLOCK)
                value = tl.load(src_head + offset, offset < HEAD_SIZE, other=0)
                tl.store(dst_head + offset, value, offset < HEAD_SIZE)
    if head == 0:
        tl.store(native_accepted + req, result)


def rebase_kda_state(
    state: torch.Tensor, starts: torch.Tensor, indices: torch.Tensor, accepted: torch.Tensor
) -> torch.Tensor:
    """Keep native KDA's read offset within the current request's query length."""
    rows = starts.numel() - 1
    if rows == 0:
        return accepted[:0]
    assert state.ndim == 4 and state.stride(-1) == 1 and state.stride(-2) == state.shape[-1]
    assert indices.ndim == 2 and indices.stride(1) == 1 and indices.shape[0] >= rows
    assert starts.stride(0) == 1 and accepted.numel() >= rows
    result = accepted.new_empty((rows,))
    _rebase_kda_state[(rows, state.shape[1])](
        state,
        starts,
        indices,
        accepted,
        result,
        state.stride(0),
        state.stride(1),
        indices.stride(0),
        accepted.stride(0),
        state.shape[0],
        indices.shape[1],
        state.shape[-2] * state.shape[-1],
        1024,
    )
    return result

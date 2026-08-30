import math
import torch
import torch.distributed._symmetric_memory as symm_mem

import triton
import triton.language as tl

from kraken import _ptx_utils as ptx_utils

STATE_PASSING_BLOCK_SIZE = 2048


@triton.jit
def _state_passing_fwd_kernel_with_cp_dist(
    # Pointers to matrices
    state_comm_ptrs,
    states_ptr, out_ptr, final_states_ptr, dA_cs_ptr, initstates_ptr, seq_idx_ptr,
    signal_pad_ptrs,
    dA_comm_ptrs,
    # Matrix dimensions
    dim, nchunks, seqlen, chunk_size,
    # Strides
    stride_states_batch, stride_states_chunk, stride_states_head, stride_states_dim,
    stride_out_batch, stride_out_chunk, stride_out_head, stride_out_dim,
    stride_final_states_batch, stride_final_states_head, stride_final_states_dim,
    stride_dA_cs_batch, stride_dA_cs_chunk, stride_dA_cs_head,
    stride_initstates_batch, stride_initstates_head, stride_initstates_dim,
    stride_seq_idx_batch, stride_seq_idx_seqlen,
    stride_state_comm_db, stride_state_comm_batch, stride_state_comm_head, stride_state_comm_dim,
    stride_dA_comm_db, stride_dA_comm_block, stride_dA_comm_batch, stride_dA_comm_head,
    # distributed parameters
    rank: tl.constexpr,
    # Meta-parameters
    WORLD_SIZE_BITS: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)
    pid_m = tl.program_id(axis=0)
    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
    final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
    if HAS_INITSTATES:
        initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
    state_comm_offsets = pid_b * stride_state_comm_batch + pid_h * stride_state_comm_head
    dA_comm_offsets = pid_b * stride_dA_comm_batch + pid_h * stride_dA_comm_head

    # if HAS_SEQ_IDX:
    #     seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim
    final_states_ptrs = final_states_ptr + offs_m * stride_final_states_dim
    dA_comm_offsets += pid_m * stride_dA_comm_block
    state_comm_offsets += offs_m * stride_state_comm_dim
    initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim

    states, dA_sum = _compute_final_states(states_ptrs, dA_cs_ptr, initstates_ptrs, offs_m, dim, nchunks, stride_states_chunk, stride_dA_cs_chunk, HAS_INITSTATES, BLOCK_SIZE)

    # store the local states at the end of the reduction to the communication buffer
    # we don't use a mask because this is intermediate data

    comm_parity = 0

    tl.store(state_comm_ptrs[0] + state_comm_offsets + comm_parity * stride_state_comm_db, states, mask=offs_m < dim)
    tl.store(dA_comm_ptrs[0] + dA_comm_offsets + comm_parity * stride_dA_comm_db, dA_sum)

    ptx_utils.symm_mem_sync(
        signal_pad_ptrs, None, rank, WORLD_SIZE, hasSubsequentMemAccess=True
    )

    # then, do the parallel scan to reduce the values together
    for shift in tl.static_range(1, WORLD_SIZE_BITS + 1):
        state_comm_ptr = state_comm_ptrs[shift]
        if state_comm_ptr is not None:
            scale = tl.exp(dA_sum)
            peer_states = tl.load(state_comm_ptr + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0)

            states = peer_states * scale + states
            dA_sum += tl.load(dA_comm_ptrs[shift] + dA_comm_offsets + comm_parity * stride_dA_comm_db)

        tl.store(state_comm_ptrs[0] + state_comm_offsets + (1 - comm_parity) * stride_state_comm_db, states, mask=offs_m < dim)
        tl.store(dA_comm_ptrs[0] + dA_comm_offsets + (1 - comm_parity) * stride_dA_comm_db, dA_sum)

        ptx_utils.symm_mem_sync(
            signal_pad_ptrs, None, rank, WORLD_SIZE, hasPreviousMemAccess=True, hasSubsequentMemAccess=True
        )

        comm_parity = 1 - comm_parity

    # finally, redo the chunk-wise computation to write the outputs

    # load the state, either from initial states or from the communication buffer
    if rank == 0:
        if not HAS_INITSTATES:
            states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
        else:
            initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
            states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    else:
        # load from the previous computed total state
        states = tl.load(state_comm_ptrs[1] + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0).to(tl.float32)

    _compute_outputs(states, states_ptrs, dA_cs_ptr, initstates_ptrs, out_ptrs, final_states_ptrs, offs_m, dim, nchunks, stride_states_chunk, stride_dA_cs_chunk, stride_out_chunk, HAS_INITSTATES, BLOCK_SIZE)

@triton.jit
def _state_passing_fwd_kernel_with_cp_dist_oneshot_all_gather(
    # Pointers to matrices
    state_comm_ptrs,
    states_ptr, out_ptr, final_states_ptr, dA_cs_ptr, initstates_ptr, seq_idx_ptr,
    signal_pad_ptrs,
    dA_comm_ptrs,
    # Matrix dimensions
    dim, nchunks, seqlen, chunk_size,
    # Strides
    stride_states_batch, stride_states_chunk, stride_states_head, stride_states_dim,
    stride_out_batch, stride_out_chunk, stride_out_head, stride_out_dim,
    stride_final_states_batch, stride_final_states_head, stride_final_states_dim,
    stride_dA_cs_batch, stride_dA_cs_chunk, stride_dA_cs_head,
    stride_initstates_batch, stride_initstates_head, stride_initstates_dim,
    stride_seq_idx_batch, stride_seq_idx_seqlen,
    stride_state_comm_db, stride_state_comm_batch, stride_state_comm_head, stride_state_comm_dim,
    stride_dA_comm_db, stride_dA_comm_block, stride_dA_comm_batch, stride_dA_comm_head,
    # distributed parameters
    rank: tl.constexpr,
    # Meta-parameters
    WORLD_SIZE_BITS: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)
    pid_m = tl.program_id(axis=0)
    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
    final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
    if HAS_INITSTATES:
        initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
    state_comm_offsets = pid_b * stride_state_comm_batch + pid_h * stride_state_comm_head
    dA_comm_offsets = pid_b * stride_dA_comm_batch + pid_h * stride_dA_comm_head

    # if HAS_SEQ_IDX:
    #     seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim
    final_states_ptrs = final_states_ptr + offs_m * stride_final_states_dim
    dA_comm_offsets += pid_m * stride_dA_comm_block
    state_comm_offsets += offs_m * stride_state_comm_dim
    initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim

    states, dA_sum = _compute_final_states(states_ptrs, dA_cs_ptr, initstates_ptrs, offs_m, dim, nchunks, stride_states_chunk, stride_dA_cs_chunk, HAS_INITSTATES, BLOCK_SIZE)

    # store the local states at the end of the reduction to the communication buffer
    # we don't use a mask because this is intermediate data

    comm_parity = 0

    tl.store(state_comm_ptrs[0] + state_comm_offsets + comm_parity * stride_state_comm_db, states, mask=offs_m < dim)
    tl.store(dA_comm_ptrs[0] + dA_comm_offsets + comm_parity * stride_dA_comm_db, dA_sum)

    ptx_utils.symm_mem_sync(
        signal_pad_ptrs, None, rank, WORLD_SIZE, hasSubsequentMemAccess=True
    )

    # then, do the parallel scan to reduce the values together
    for shift in tl.static_range(1, WORLD_SIZE_BITS + 1):
        state_comm_ptr = state_comm_ptrs[shift]
        if state_comm_ptr is not None:
            scale = tl.exp(dA_sum)
            peer_states = tl.load(state_comm_ptr + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0)

            states = peer_states * scale + states
            dA_sum += tl.load(dA_comm_ptrs[shift] + dA_comm_offsets + comm_parity * stride_dA_comm_db)

        tl.store(state_comm_ptrs[0] + state_comm_offsets + (1 - comm_parity) * stride_state_comm_db, states, mask=offs_m < dim)
        tl.store(dA_comm_ptrs[0] + dA_comm_offsets + (1 - comm_parity) * stride_dA_comm_db, dA_sum)

        ptx_utils.symm_mem_sync(
            signal_pad_ptrs, None, rank, WORLD_SIZE, hasPreviousMemAccess=True, hasSubsequentMemAccess=True
        )

        comm_parity = 1 - comm_parity

    # finally, redo the chunk-wise computation to write the outputs

    # load the state, either from initial states or from the communication buffer
    if rank == 0:
        if not HAS_INITSTATES:
            states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
        else:
            initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
            states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    else:
        # load from the previous computed total state
        states = tl.load(state_comm_ptrs[1] + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0).to(tl.float32)

    _compute_outputs(states, states_ptrs, dA_cs_ptr, initstates_ptrs, out_ptrs, final_states_ptrs, offs_m, dim, nchunks, stride_states_chunk, stride_dA_cs_chunk, stride_out_chunk, HAS_INITSTATES, BLOCK_SIZE)


@triton.jit
def _compute_final_states(
    states_ptrs, dA_cs_ptr, initstates_ptrs, offs_m, 
    dim, nchunks, 
    stride_states_chunk, stride_dA_cs_chunk, 
    HAS_INITSTATES: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    if not HAS_INITSTATES:
        states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
    else:
        states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)

    # seq_idx = 0

    # our monoid is over pairs (state, dA_sum)
    # the update function is
    # (s1, a1) o (s2, a2) = (exp(a2) * s1 + s2, a1 + a2)

    dA_sum = tl.zeros((), dtype=tl.float32)

    # first, compute the final chunk value
    for c in range(nchunks):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        dA_sum += dA_cs
        scale = tl.exp(dA_cs)
        # if HAS_SEQ_IDX:
        #     seq_idx_new = tl.load(seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen)
        #     scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
        #     seq_idx = seq_idx_new
        states = scale * states + new_states
        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk

    return states, dA_sum

@triton.jit
def _compute_outputs(
    states,
    states_ptrs, dA_cs_ptr, initstates_ptrs, out_ptrs, final_states_ptrs, offs_m,
    dim, nchunks, 
    stride_states_chunk, stride_dA_cs_chunk, stride_out_chunk,
    HAS_INITSTATES: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    tl.store(out_ptrs, states, mask=offs_m < dim)
    out_ptrs += stride_out_chunk

    for c in range(nchunks):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        scale = tl.exp(dA_cs)
        # if HAS_SEQ_IDX:
        #     seq_idx_new = tl.load(seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen)
        #     scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
        #     seq_idx = seq_idx_new
        states = scale * states + new_states
        if c < nchunks - 1:
            tl.store(out_ptrs, states, mask=offs_m < dim)
        else:
            tl.store(final_states_ptrs, states, mask=offs_m < dim)
        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk
        out_ptrs += stride_out_chunk

@triton.jit
def _state_passing_fwd_kernel_with_cp_dist(
    # Pointers to matrices
    state_comm_ptrs,
    states_ptr, out_ptr, final_states_ptr, dA_cs_ptr, initstates_ptr, seq_idx_ptr,
    signal_pad_ptrs,
    dA_comm_ptrs,
    # Matrix dimensions
    dim, nchunks, seqlen, chunk_size,
    # Strides
    stride_states_batch, stride_states_chunk, stride_states_head, stride_states_dim,
    stride_out_batch, stride_out_chunk, stride_out_head, stride_out_dim,
    stride_final_states_batch, stride_final_states_head, stride_final_states_dim,
    stride_dA_cs_batch, stride_dA_cs_chunk, stride_dA_cs_head,
    stride_initstates_batch, stride_initstates_head, stride_initstates_dim,
    stride_seq_idx_batch, stride_seq_idx_seqlen,
    stride_state_comm_db, stride_state_comm_batch, stride_state_comm_head, stride_state_comm_dim,
    stride_dA_comm_db, stride_dA_comm_block, stride_dA_comm_batch, stride_dA_comm_head,
    # distributed parameters
    rank: tl.constexpr,
    # Meta-parameters
    WORLD_SIZE_BITS: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)
    pid_m = tl.program_id(axis=0)
    states_ptr += pid_b * stride_states_batch + pid_h * stride_states_head
    dA_cs_ptr += pid_b * stride_dA_cs_batch + pid_h * stride_dA_cs_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
    final_states_ptr += pid_b * stride_final_states_batch + pid_h * stride_final_states_head
    if HAS_INITSTATES:
        initstates_ptr += pid_b * stride_initstates_batch + pid_h * stride_initstates_head
    state_comm_offsets = pid_b * stride_state_comm_batch + pid_h * stride_state_comm_head
    dA_comm_offsets = pid_b * stride_dA_comm_batch + pid_h * stride_dA_comm_head

    # if HAS_SEQ_IDX:
    #     seq_idx_ptr += pid_b * stride_seq_idx_batch

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim
    final_states_ptrs = final_states_ptr + offs_m * stride_final_states_dim
    dA_comm_offsets += pid_m * stride_dA_comm_block
    state_comm_offsets += offs_m * stride_state_comm_dim

    initial_states_ptrs = states_ptrs
    initial_dA_cs_ptr = dA_cs_ptr

    comm_parity = 0

    # Each rank contributes the affine transform for its local segment.  The
    # user-provided initial state belongs at the beginning of the *global*
    # sequence, so seed it on rank 0 only.  Seeding every rank double-counts a
    # non-zero initial state while composing the per-rank transforms.
    if not HAS_INITSTATES or rank != 0:
        states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
    else:
        initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
        states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)

    # seq_idx = 0

    # our monoid is over pairs (state, dA_sum)
    # the update function is
    # (s1, a1) o (s2, a2) = (exp(a2) * s1 + s2, a1 + a2)

    dA_sum = tl.zeros((), dtype=tl.float32)

    # first, compute the final chunk value
    for c in range(nchunks):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        dA_sum += dA_cs
        scale = tl.exp(dA_cs)
        # if HAS_SEQ_IDX:
        #     seq_idx_new = tl.load(seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen)
        #     scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
        #     seq_idx = seq_idx_new
        states = scale * states + new_states
        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk

    # store the local states at the end of the reduction to the communication buffer
    # we don't use a mask because this is intermediate data

    tl.store(state_comm_ptrs[0] + state_comm_offsets + comm_parity * stride_state_comm_db, states, mask=offs_m < dim)
    tl.store(dA_comm_ptrs[0] + dA_comm_offsets + comm_parity * stride_dA_comm_db, dA_sum)

    ptx_utils.symm_mem_sync(
        signal_pad_ptrs, None, rank, WORLD_SIZE, hasSubsequentMemAccess=True
    )

    # then, do the parallel scan to reduce the values together
    for shift in tl.static_range(1, WORLD_SIZE_BITS + 1):
        state_comm_ptr = state_comm_ptrs[shift]
        if state_comm_ptr is not None:
            scale = tl.exp(dA_sum)
            peer_states = tl.load(state_comm_ptr + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0)

            states = peer_states * scale + states
            dA_sum += tl.load(dA_comm_ptrs[shift] + dA_comm_offsets + comm_parity * stride_dA_comm_db)

        tl.store(state_comm_ptrs[0] + state_comm_offsets + (1 - comm_parity) * stride_state_comm_db, states, mask=offs_m < dim)
        tl.store(dA_comm_ptrs[0] + dA_comm_offsets + (1 - comm_parity) * stride_dA_comm_db, dA_sum)

        ptx_utils.symm_mem_sync(
            signal_pad_ptrs, None, rank, WORLD_SIZE, hasPreviousMemAccess=True, hasSubsequentMemAccess=True
        )

        comm_parity = 1 - comm_parity

    # finally, redo the chunk-wise computation to write the outputs

    # load the state, either from initial states or from the communication buffer
    if rank == 0:
        if not HAS_INITSTATES:
            states = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)
        else:
            initstates_ptrs = initstates_ptr + offs_m * stride_initstates_dim
            states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    else:
        # load from the previous computed total state
        states = tl.load(state_comm_ptrs[1] + state_comm_offsets + comm_parity * stride_state_comm_db, mask=offs_m < dim, other=0.0).to(tl.float32)

    ptx_utils.symm_mem_sync(
        signal_pad_ptrs, None, rank, WORLD_SIZE, hasPreviousMemAccess=True
    )

    states_ptrs = initial_states_ptrs
    dA_cs_ptr = initial_dA_cs_ptr

    tl.store(out_ptrs, states, mask=offs_m < dim)
    out_ptrs += stride_out_chunk

    for c in range(nchunks):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        scale = tl.exp(dA_cs)
        # if HAS_SEQ_IDX:
        #     seq_idx_new = tl.load(seq_idx_ptr + (min((c + 1) * chunk_size, seqlen) - 1) * stride_seq_idx_seqlen)
        #     scale = tl.where(seq_idx_new == seq_idx, scale, 0.0)
        #     seq_idx = seq_idx_new
        states = scale * states + new_states
        if c < nchunks - 1:
            tl.store(out_ptrs, states, mask=offs_m < dim)
        else:
            tl.store(final_states_ptrs, states, mask=offs_m < dim)
        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk
        out_ptrs += stride_out_chunk

class _StatePassingWorkspace:
    """Reusable symmetric-memory buffers for one operator configuration."""

    def __init__(self, *, batch, nheads, dim, group, device):
        self.block_size = STATE_PASSING_BLOCK_SIZE
        self.rank = group.rank()
        self.world_size = group.size()
        self.world_size_bits = math.ceil(math.log2(self.world_size))

        self.state_comm_shape = (2, batch, nheads, dim)
        self.dA_comm_shape = (
            2,
            triton.cdiv(dim, self.block_size),
            batch,
            nheads,
        )
        self.state_comm_numel = math.prod(self.state_comm_shape)
        total_numel = self.state_comm_numel + math.prod(self.dA_comm_shape)

        # The recurrence and scan are evaluated in FP32.  Keeping the
        # communication workspace in the input dtype silently truncates both
        # the state and dA prefix at every rank boundary for BF16/FP16 inputs.
        self.buffer = symm_mem.empty(
            total_numel, device=device, dtype=torch.float32
        )
        self.handle = symm_mem.rendezvous(self.buffer, group)
        self.signal_pad_ptrs = self.handle.signal_pad_ptrs_dev

        reduction_peers = [self.rank] + [
            self.rank - (1 << i) for i in range(self.world_size_bits)
        ]
        self.state_comm_ptrs = tuple(
            self.handle.get_buffer(
                peer,
                self.state_comm_shape,
                self.buffer.dtype,
                storage_offset=0,
            )
            if peer >= 0
            else None
            for peer in reduction_peers
        )
        self.dA_comm_ptrs = tuple(
            self.handle.get_buffer(
                peer,
                self.dA_comm_shape,
                self.buffer.dtype,
                storage_offset=self.state_comm_numel,
            )
            if peer >= 0
            else None
            for peer in reduction_peers
        )


_workspace_cache = {}


def clear_workspace_cache():
    """Release cached workspaces after all operator launches have completed."""
    _workspace_cache.clear()


def _workspace_key(*, batch, nheads, dim, group, device):
    group_name = getattr(group, "group_name", None)
    if group_name is None:
        group_name = id(group)
    return (
        group_name,
        group.rank(),
        group.size(),
        torch.device(device).index,
        batch,
        nheads,
        dim,
    )


def _get_workspace(*, batch, nheads, dim, group, device):
    key = _workspace_key(
        batch=batch, nheads=nheads, dim=dim, group=group, device=device
    )
    workspace = _workspace_cache.get(key)
    if workspace is None:
        workspace = _StatePassingWorkspace(
            batch=batch, nheads=nheads, dim=dim, group=group, device=device
        )
        _workspace_cache[key] = workspace
    return workspace


def _state_passing_fwd_cp_dist(
    states,
    dA_chunk_cumsum,
    initial_states=None,
    out_dtype=None,
    group=None,
):
    if group is None:
        raise ValueError("group must be an initialized distributed process group")
    if not states.is_cuda or not dA_chunk_cumsum.is_cuda:
        raise ValueError("states and dA_chunk_cumsum must be CUDA tensors")
    if states.device != dA_chunk_cumsum.device:
        raise ValueError("states and dA_chunk_cumsum must be on the same device")

    batch, nchunks, nheads, dim = states.shape
    if dA_chunk_cumsum.shape != (batch, nheads, nchunks):
        raise ValueError(
            "dA_chunk_cumsum must have shape "
            f"{(batch, nheads, nchunks)}, got {tuple(dA_chunk_cumsum.shape)}"
        )
    if initial_states is not None:
        if initial_states.shape != (batch, nheads, dim):
            raise ValueError(
                "initial_states must have shape "
                f"{(batch, nheads, dim)}, got {tuple(initial_states.shape)}"
            )
        if initial_states.device != states.device:
            raise ValueError("initial_states must be on the same device as states")
    out_dtype = states.dtype if out_dtype is None else out_dtype

    workspace = _get_workspace(
        batch=batch,
        nheads=nheads,
        dim=dim,
        group=group,
        device=states.device,
    )
    state_comm_ptrs = workspace.state_comm_ptrs
    dA_comm_ptrs = workspace.dA_comm_ptrs

    out = torch.empty((batch, nchunks, nheads, dim), device=states.device, dtype=out_dtype)
    final_states = torch.empty((batch, nheads, dim), device=states.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(dim, META['BLOCK_SIZE']), batch, nheads)
    with torch.cuda.device(states.device.index):
        _state_passing_fwd_kernel_with_cp_dist[grid](
            state_comm_ptrs,
            states, out, final_states, dA_chunk_cumsum, initial_states, None,
            workspace.signal_pad_ptrs,
            dA_comm_ptrs,
            dim, nchunks,  0,  0,
            states.stride(0), states.stride(1), states.stride(2), states.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            final_states.stride(0), final_states.stride(1), final_states.stride(2),
            dA_chunk_cumsum.stride(0), dA_chunk_cumsum.stride(2), dA_chunk_cumsum.stride(1),
            *((initial_states.stride(0), initial_states.stride(1), initial_states.stride(2)) if initial_states is not None else (0, 0, 0)),
            *(0, 0),
            state_comm_ptrs[0].stride(0), state_comm_ptrs[0].stride(1), state_comm_ptrs[0].stride(2), state_comm_ptrs[0].stride(3),
            dA_comm_ptrs[0].stride(0), dA_comm_ptrs[0].stride(1), dA_comm_ptrs[0].stride(2), dA_comm_ptrs[0].stride(3),
            rank=workspace.rank,
            WORLD_SIZE_BITS=workspace.world_size_bits,
            WORLD_SIZE=workspace.world_size,
            HAS_INITSTATES=initial_states is not None,
            BLOCK_SIZE=workspace.block_size,
        )

    return out, final_states

import torch
import torch.distributed as dist
from triton.testing import do_bench
import sys
import os

from state_passing_orig import _state_passing_fwd
from parallel_state_passing import _state_passing_fwd_cp_dist

def gather_all_states(states: torch.Tensor, dA_chunk_cumsum: torch.Tensor, group: dist.ProcessGroup):
    world_size = group.size()
    batch, nchunks, nheads, dim = states.shape

    assert dA_chunk_cumsum.shape == (batch, nheads, nchunks)

    all_states = torch.empty((world_size, batch, nchunks, nheads, dim), device=states.device, dtype=states.dtype)
    dist.all_gather_into_tensor(all_states, states, group=group)
    all_states = all_states.permute(1, 0, 2, 3, 4).contiguous().view(batch, world_size * nchunks, nheads, dim)

    all_dA_chunk_cumsum = torch.empty((world_size, batch, nheads, nchunks), device=dA_chunk_cumsum.device, dtype=dA_chunk_cumsum.dtype)
    dist.all_gather_into_tensor(all_dA_chunk_cumsum, dA_chunk_cumsum, group=group)
    all_dA_chunk_cumsum = all_dA_chunk_cumsum.permute(1, 2, 0, 3).contiguous().view(batch, nheads, world_size * nchunks)

    return all_states, all_dA_chunk_cumsum

def ref_slow_allgather(states: torch.Tensor, dA_chunk_cumsum: torch.Tensor, initial_states: torch.Tensor, group: dist.ProcessGroup):
    world_size = group.size()
    rank = group.rank()
    batch, nchunks, nheads, dim = states.shape

    assert dA_chunk_cumsum.shape == (batch, nheads, nchunks)

    all_states, all_dA_chunk_cumsum = gather_all_states(
        states, dA_chunk_cumsum, group
    )

    output, final_states = _state_passing_fwd(states=all_states, dA_chunk_cumsum=all_dA_chunk_cumsum, initial_states=initial_states)

    if rank != world_size - 1:
        final_states = output[:, (rank + 1) * nchunks, :, :]

    return output[:, rank * nchunks:(rank + 1) * nchunks, :, :], final_states

def check_correctness(states: torch.Tensor, dA_chunk_cumsum: torch.Tensor, initial_states: torch.Tensor, group: dist.ProcessGroup):
    rank = group.rank()
    world_size = group.size()
    batch, nchunks, nheads, dim = states.shape

    print(f"{rank=} Starting distributed state passing", file=sys.stderr)
    output_dist, final_states_dist = _state_passing_fwd_cp_dist(states, dA_chunk_cumsum, initial_states, group=dist.group.WORLD)

    print(f"{rank=} Starting ref state passing", file=sys.stderr)
    output_ref, final_states_ref = ref_slow_allgather(states, dA_chunk_cumsum, initial_states, dist.group.WORLD)

    first_states_tensor = torch.empty(world_size, batch, nheads, dim, device='cuda', dtype=torch.float)
    dist.all_gather_into_tensor(first_states_tensor, output_dist[:, 0, :, :].contiguous(), group=dist.group.WORLD)

    print(f"{rank=} Checking results", file=sys.stderr)

    if final_states_ref is not None:
        torch.testing.assert_close(
            final_states_dist,
            final_states_ref,
            atol=1e-6,
            rtol=1e-5,
            msg=lambda msg: f"rank={rank} final state mismatch: {msg}",
        )

        if rank < world_size - 1:
            target = first_states_tensor[rank + 1]
            torch.testing.assert_close(
                target,
                final_states_ref,
                atol=1e-6,
                rtol=1e-5,
                msg=lambda msg: (
                    f"rank={rank} state was not forwarded to rank={rank + 1}: "
                    f"{msg}"
                ),
            )

    torch.testing.assert_close(
        output_dist,
        output_ref,
        atol=1e-6,
        rtol=1e-5,
        msg=lambda msg: f"rank={rank} output mismatch: {msg}",
    )

def benchmark(states: torch.Tensor, dA_chunk_cumsum: torch.Tensor, initial_states: torch.Tensor, group: dist.ProcessGroup):
    all_states, all_dA_chunk_cumsum = gather_all_states(states, dA_chunk_cumsum, group)

    def run_ref():
        return _state_passing_fwd(states=all_states, dA_chunk_cumsum=all_dA_chunk_cumsum, initial_states=initial_states)

    def run_dist():
        return _state_passing_fwd_cp_dist(states, dA_chunk_cumsum, initial_states, group=dist.group.WORLD)

    ref_speed = do_bench(run_ref)
    dist_speed = do_bench(run_dist)

    print(f'Ref: {ref_speed}')
    print(f'Dist: {dist_speed}')


def main():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(f"cuda:{local_rank}")
    dist.init_process_group("nccl")
    torch.manual_seed(1234 + rank)

    TOTAL_NCHUNKS = 1024
    BATCH = 4
    NHEADS = 8
    DIM = 256 * 256

    NCHUNKS = TOTAL_NCHUNKS // world_size

    states = torch.randn(BATCH, NCHUNKS, NHEADS, DIM, device='cuda', dtype=torch.float)
    dA_chunk_cumsum = torch.log(torch.sigmoid(torch.randn(BATCH, NHEADS, NCHUNKS, device='cuda', dtype=torch.float)))
    # A non-zero initial state is required to catch accidental once-per-rank
    # injection during the distributed prefix scan.
    initial_states = torch.randn(
        BATCH, NHEADS, DIM, device='cuda', dtype=torch.float
    )
    # The initial state is global input and must be identical on every rank.
    dist.broadcast(initial_states, src=0)

    check_correctness(states, dA_chunk_cumsum, initial_states, group=dist.group.WORLD)
    benchmark(states, dA_chunk_cumsum, initial_states, group=dist.group.WORLD)



if __name__ == '__main__': 
    main()

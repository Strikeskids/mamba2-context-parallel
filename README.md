# Mamba-2 context-parallel state passing

This repository is an experimental Triton implementation of context-parallel
state passing for Mamba-2.  Each rank evaluates its local recurrent segment,
then a symmetric-memory prefix scan composes the per-rank affine transforms so
that every rank starts from the correct global state.

## Status

This is research code, not a packaged Mamba-2 integration.  The distributed
path depends on PyTorch's private
`torch.distributed._symmetric_memory` module and Kraken's private PTX helpers.
Those APIs can change without notice.  The code currently implements forward
state passing only; sequence-index resets and autograd are not implemented in
the context-parallel path.

The implementation assumes:

- one CUDA device per process;
- an initialized NCCL process group;
- peer-accessible symmetric memory (the intended target is NVLink/NVSwitch);
- identical collective call order and tensor shapes on every rank; and
- rank order matching contiguous sequence order; and
- calls sharing a cached workspace are serialized rather than launched on
  overlapping CUDA streams.

## What the distributed operator does

For a local segment, state passing is the affine transform

```text
F(x) = exp(A) * x + S
```

The scan composes these transforms in rank order.  The user-provided initial
state is injected only at rank 0, because it belongs at the start of the global
sequence.  Cross-rank state and `A` prefixes are communicated in FP32 even when
input/output tensors use BF16 or FP16.

`_state_passing_fwd_cp_dist` caches one symmetric-memory workspace per process
group, device, and `(batch, heads, state_dim)` shape.  Reusing the workspace is
important: allocation and rendezvous are setup costs and must not occur in the
steady-state benchmark.  Call `clear_workspace_cache()` only after outstanding
CUDA work has completed.

## Run the correctness and latency harness

Make PyTorch, Triton, and Kraken importable, then launch one process per GPU:

```bash
torchrun --standalone --nproc-per-node=8 test_psp.py
```

The harness compares each rank with an all-gather reference, uses a nonzero
initial state, and raises on any mismatch.  It prints the local reference and
distributed kernel latency in milliseconds.

Before publishing performance numbers, test at least:

- world sizes 2, 3, 4, and 8 (3 exercises a non-power-of-two scan);
- FP32 and BF16 inputs;
- nonzero and absent initial states;
- small and production-representative state dimensions; and
- repeated calls while checking that allocated memory reaches a plateau.

Report hardware topology, GPU model, PyTorch/Triton/Kraken/NCCL versions,
tensor shapes, dtype, warmup, repetitions, and whether setup time is excluded.

## Known limitations

- No backward kernel.
- No `seq_idx` reset semantics in the distributed path.
- No multi-node transport validation.
- No public version pins for the private PyTorch/Kraken APIs.
- The checked-in benchmark is too large for some systems; adjust its constants
  deliberately and report the exact shape used.

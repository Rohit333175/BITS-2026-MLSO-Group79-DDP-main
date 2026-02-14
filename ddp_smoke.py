# ddp_smoke.py
"""
Distributed "smoke test" for PyTorch process groups.

Purpose
-------
- Verifies that torch.distributed can initialize a process group.
- Runs a simple all_reduce (SUM) across ranks to confirm collective comms work.

How to run (examples)
---------------------
# CPU / GLOO (multi-process on one machine)
BACKEND=gloo torchrun --standalone --nproc_per_node=2 ddp_smoke.py

# GPU / NCCL (typically 1 GPU per rank; on single-GPU machine keep nproc_per_node=1)
BACKEND=nccl torchrun --standalone --nproc_per_node=1 ddp_smoke.py
"""

import os
import datetime

import torch
import torch.distributed as dist


def log(msg: str) -> None:
    """Flush prints immediately so logs appear in rank order when possible."""
    print(msg, flush=True)


def main() -> None:
    # Safety timeout: fail fast if ranks cannot rendezvous / communicate.
    timeout = datetime.timedelta(seconds=60)

    # Backend selection via env var to match README usage.
    backend = os.environ.get("BACKEND", "nccl")
    log(f"[pid {os.getpid()}] backend={backend}")

    # Initialize the process group (torchrun sets env vars like RANK/WORLD_SIZE).
    dist.init_process_group(backend=backend, timeout=timeout)

    rank = dist.get_rank()
    world = dist.get_world_size()
    log(f"[rank {rank}] init ok, world={world}")

    # If using NCCL, CUDA must be available and (in practice) there should be 1 GPU per rank.
    if backend == "nccl":
        assert torch.cuda.is_available(), "NCCL requires CUDA, but torch.cuda.is_available() is False"

        # Guard: common failure mode on single-GPU machines if user launches >1 process with NCCL.
        if world > torch.cuda.device_count():
            raise RuntimeError(
                f"NCCL world_size={world} > num_gpus={torch.cuda.device_count()} (need 1 GPU per rank). "
                f"Use BACKEND=gloo for multi-proc on this machine."
            )

        # Map rank->GPU using LOCAL_RANK (set by torchrun). Defaults to 0 if missing.
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)

        # Place the tensor on the correct GPU.
        x = torch.tensor([rank], device="cuda", dtype=torch.float32)
    else:
        # GLOO backend works on CPU tensors.
        x = torch.tensor([rank], dtype=torch.float32)

    # SUM across all ranks: result should be 0+1+...+(world-1) = world*(world-1)/2
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    log(f"[rank {rank}] all_reduce sum = {x.item()}")

    # Clean shutdown.
    dist.destroy_process_group()
    log(f"[rank {rank}] done")


if __name__ == "__main__":
    main()

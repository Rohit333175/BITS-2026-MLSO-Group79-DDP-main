# train_ddp.py
"""
Core DDP training script (CIFAR-10 / ResNet-18) for ML Systems Optimization.

What this does
--------------
- Supports single-process (non-distributed) and torchrun-based distributed runs.
- Implements *synchronous data-parallel SGD* using DistributedDataParallel (DDP).
- Uses a *fixed GLOBAL batch size* (default: 128). As world_size increases,
  per-rank (local) batch size decreases: local_bs = global_bs / world_size.
- Logs per-epoch metrics to a CSV file (rank0 only):
    epoch, world_size, device, backend, global/local batch, train loss, val acc,
    epoch time, throughput, wall time.

Typical runs (from README)
-------------------------
# CPU scaling (gloo)
torchrun --standalone --nproc_per_node=4 train_ddp.py \
  --device cpu --backend gloo --epochs 5 --log_csv results/logs/cpu_p4.csv

# GPU baseline on a single-GPU machine (nccl + 1 process)
torchrun --standalone --nproc_per_node=1 train_ddp.py \
  --device cuda --backend nccl --epochs 5 --amp --log_csv results/logs/gpu_p1.csv
"""

import os
import time
import csv
import argparse
import random
from typing import Optional

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms, models


# -------------------------
# Reproducibility utilities
# -------------------------
def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for more repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Safe to call even on CPU-only setups; it will no-op if CUDA is unavailable.
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Distributed helpers
# -------------------------
def is_dist() -> bool:
    """True iff torch.distributed is available *and* process group is initialized."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Rank id (0..world_size-1). Defaults to 0 in non-distributed mode."""
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    """Number of ranks. Defaults to 1 in non-distributed mode."""
    return dist.get_world_size() if is_dist() else 1


def rank0_print(*args, **kwargs) -> None:
    """Print only from rank 0 to keep logs clean."""
    if get_rank() == 0:
        print(*args, **kwargs, flush=True)


# -------------------------
# Evaluation + Training
# -------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """
    Compute classification accuracy on a dataloader.

    Note: In this project, evaluation is done on rank0 only for simplicity.
    """
    model.eval()
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.numel()

    return correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    amp: bool = False,
) -> float:
    """
    Train for one epoch and return the *global* average training loss.

    Implementation notes
    --------------------
    - When using DDP, each rank processes its own shard of the data (via DistributedSampler).
    - DDP automatically all-reduces gradients during backward().
    - We additionally all-reduce (total_loss, total_samples) to report a global mean loss.
    """
    model.train()

    total_loss = 0.0
    total_samples = 0

    # AMP is only meaningful on CUDA; caller controls `amp` flag.
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if amp:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

    # Average loss across ranks (for nicer logs).
    if is_dist():
        t = torch.tensor([total_loss, total_samples], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        total_loss, total_samples = t.tolist()

    return total_loss / max(int(total_samples), 1)


# -------------------------
# Main
# -------------------------
def main() -> None:
    p = argparse.ArgumentParser()

    # Platform / distribution
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    p.add_argument("--amp", action="store_true", help="Use AMP (cuda only)")

    # Training
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument(
        "--global_batch_size",
        type=int,
        default=128,
        help="GLOBAL batch size (fixed across P). Each rank gets global_batch_size/world_size.",
    )
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--num_workers", type=int, default=2)

    # Data / model
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--model", choices=["resnet18"], default="resnet18")

    # Logging
    p.add_argument("--log_csv", type=str, default="./results/logs/run.csv")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    set_seed(args.seed)

    # Initialize distributed if launched by torchrun.
    # torchrun typically sets RANK and WORLD_SIZE.
    launched_with_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if launched_with_torchrun:
        dist.init_process_group(backend=args.backend)

    rank = get_rank()
    world = get_world_size()

    # Device setup.
    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available"

        # NOTE: In true multi-GPU, you would set device to LOCAL_RANK.
        # This lab environment has a single Tesla T4, so we pin to cuda:0.
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    # Fixed global batch -> per-rank local batch.
    if args.global_batch_size % world != 0:
        # Only rank0 raises (other ranks return) to avoid multi-rank traceback spam.
        if rank == 0:
            raise ValueError(
                f"global_batch_size ({args.global_batch_size}) must be divisible by world_size ({world})"
            )
        return

    local_bs = args.global_batch_size // world

    rank0_print("=== Run config ===")
    rank0_print(f"device={args.device} backend={args.backend} world_size={world}")
    rank0_print(f"global_batch_size={args.global_batch_size} local_batch_size={local_bs}")
    rank0_print(
        f"epochs={args.epochs} lr={args.lr} momentum={args.momentum} "
        f"wd={args.weight_decay} amp={args.amp}"
    )

    # CIFAR-10 transforms.
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    # Datasets (download=True for reproducibility in fresh VMs).
    train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=test_tf)

    # Distributed sampler splits training data across ranks (no overlap).
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True) if is_dist() else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=local_bs,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
        drop_last=True,  # keep steps per epoch consistent across ranks
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
    )

    # Model: ResNet-18 adapted to CIFAR-10 (10 classes).
    if args.model == "resnet18":
        model = models.resnet18(num_classes=10)
    else:
        raise ValueError("Unknown model")

    model.to(device)

    # Wrap with DDP if distributed.
    # - For NCCL multi-GPU you normally pass device_ids=[local_rank].
    # - Here we keep it simple for a single-GPU lab setup.
    if is_dist():
        if args.backend == "nccl":
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[0] if args.device == "cuda" else None
            )
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )

    # Prepare CSV logging (rank0 only).
    if rank == 0:
        os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
        write_header = not os.path.exists(args.log_csv)
        with open(args.log_csv, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(
                    [
                        "epoch",
                        "world_size",
                        "device",
                        "backend",
                        "global_batch_size",
                        "local_batch_size",
                        "train_loss",
                        "val_acc",
                        "epoch_time_sec",
                        "throughput_img_per_sec",
                        "wall_time_sec",
                    ]
                )

    start_wall = time.time()

    for epoch in range(1, args.epochs + 1):
        # Important for DistributedSampler shuffling: ensures different shard order each epoch.
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        t0 = time.time()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            amp=(args.amp and args.device == "cuda"),
        )
        epoch_time = time.time() - t0

        # Eval (rank0 only, on full test set).
        val_acc: Optional[float] = None
        if rank == 0:
            core_model = model.module if hasattr(model, "module") else model
            val_acc = evaluate(core_model, test_loader, device)

        # Throughput estimate:
        # steps_per_epoch * global_batch_size / epoch_time
        steps = len(train_loader)
        samples = steps * args.global_batch_size
        throughput = samples / max(epoch_time, 1e-9)

        wall_time = time.time() - start_wall

        rank0_print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"acc={val_acc if val_acc is not None else float('nan'):.4f} | "
            f"time={epoch_time:.2f}s | thr={throughput:.1f} img/s"
        )

        if rank == 0:
            with open(args.log_csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        epoch,
                        world,
                        args.device,
                        args.backend,
                        args.global_batch_size,
                        local_bs,
                        f"{train_loss:.6f}",
                        f"{val_acc:.6f}",
                        f"{epoch_time:.6f}",
                        f"{throughput:.6f}",
                        f"{wall_time:.6f}",
                    ]
                )

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

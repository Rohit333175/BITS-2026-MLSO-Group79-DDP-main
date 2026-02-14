# ML Systems Optimization – Distributed SGD (DDP)

**BITS Pilani | Group 79 Assignment**

This project implements and evaluates synchronous data-parallel mini-batch SGD using PyTorch **Distributed Data Parallel (DDP)**. We analyze scaling behavior, throughput, and "time-to-accuracy" benchmarks on both CPU and GPU backends.

## 1. Platform & Environment

Experiments were executed on the **AWS OSHA Cloud Lab** VM:

* **OS:** Rocky Linux 9.6
* **CPU:** 4 vCPUs
* **RAM:** ~15 GiB
* **GPU:** 1× NVIDIA Tesla T4 (16 GiB)
* **Software:** PyTorch 2.5.1 + CUDA 12.1

> **Note:** Due to the single-GPU constraint, true multi-GPU scaling is characterized by CPU multi-process scaling (GLOO) for .

## 2. Repository Structure

```text
.
├── ddp_smoke.py       # Distributed backend verification
├── train_ddp.py       # Core DDP training (CIFAR-10 / ResNet-18)
├── plot_results.py    # Performance visualization utility
├── scripts/
│   └── run_all.sh     # Reproducibility script
├── results/
│   ├── logs/          # CSV execution logs
│   └── plots/         # Generated PNG analysis charts
├── requirements.txt   # Dependency list
└── README.md

```

## 3. Installation & Setup

Create a virtual environment and install the required dependencies:

```bash
# Recommendation: use a virtual environment
pip install -r requirements.txt

```

## 4. Execution Workflow

### Step 1: Verification

Run a smoke test to ensure the distributed process group initializes correctly:

```bash
# CPU / GLOO Test
BACKEND=gloo torchrun --standalone --nproc_per_node=2 ddp_smoke.py

# GPU / NCCL Test
BACKEND=nccl torchrun --standalone --nproc_per_node=1 ddp_smoke.py

```

### Step 2: Running Benchmarks

We evaluate the system using a **fixed global batch size (B=128)**. This means as  increases, the local batch size  decreases.

```bash
# Example: CPU Training with 4 workers
torchrun --standalone --nproc_per_node=4 train_ddp.py \
    --device cpu --backend gloo --epochs 5 --log_csv results/logs/cpu_p4.csv

```

### Step 3: Automated Reproducibility

You can execute the entire experimental pipeline (Smoke tests -> GPU baseline -> CPU scaling -> Plotting) with a single command:

```bash
chmod +x scripts/run_all.sh
./scripts/run_all.sh

```

## 5. Performance Analysis

The project generates four key visualizations in `results/plots/`:

1. **Epoch Time vs P:** Measures iteration latency.
2. **Throughput vs P:** Measures images processed per second.
3. **Speedup vs P:** Compares scaling efficiency against the  baseline.
4. **Accuracy vs Wall-time:** Evaluates convergence speed.

## 6. Contributors (Group 79)

* **Akash Kumar** (2024AC05843)
* **Avatapalli Nayana Teja** (2024AC05658)
* **Manish Kumar** (2024AD05375)
* **Pidaparthi V. S. Rohit** (2024AC05664)
* **Sanchi Jain** (2024AD05227)

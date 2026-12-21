# Resource measurement

The artifact does not require or reject a particular GPU model, host type,
virtualization method, or deployment location. Reproduction command names are
the paper modes: Quick, Representative raw, Semi-full, and Full.

The hardware that a run detects is recorded in its reports.

Every pipeline stage records:

- wall-clock time;
- sampled system CPU utilization;
- process-tree RSS when available;
- detected GPU name and total VRAM when present;
- device-wide GPU memory and utilization when present;
- system disk I/O and run-root disk consumption;
- worker, prediction-batch, and cache settings.

Run resource measurements on an otherwise idle system where practical.

Print a standalone snapshot for a paper mode with:

```bash
slmr-bench hardware --mode quick --work-root runs
slmr-bench hardware --mode representative-raw --work-root runs
slmr-bench hardware --mode semi-full --work-root runs
slmr-bench hardware --mode full --work-root runs
```

`validate-track` records the same snapshot automatically. It does not enforce
a GPU model or device count. `SLMR_GPU_DEVICES` remains available for explicit
device selection. Under the canonical scheduler, one selected GPU processes
both foundation models; with two selected GPUs, F1 uses the first and F2 the
second. The optional accelerated scheduler uses a shared work-conserving GPU
queue and separately records that non-canonical policy.

## Resource recommendations

The Full-mode recommendation is at least 256 GiB system RAM, one CUDA-capable
GPU with at least 80 GiB VRAM, and 50 GiB free working disk beyond datasets
and checkpoints. It was derived from a complete Full PASS and does not impose
a particular GPU product, host type, or virtualization method.

Each component run writes `resource_report.json`. A compact review bundle can
be created with:

```bash
slmr-bench bundle-results --run-root /path/to/run
```

The bundle excludes raw datasets, row-level predictions, masks, checkpoints,
and credentials.

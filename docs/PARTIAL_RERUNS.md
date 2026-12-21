# Partial reruns and diagnostics

The authoritative reproduction workflow is
[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md). Use the component commands
below only to diagnose a failed stage or rerun one component. They do not
replace an official mode result. `reproduce` does not acquire the checkpoints
(`slmr-bench inputs checkpoints` does) and ends with a failure, not
`INPUT_REQUIRED`, when an input is missing.

## Quick

```bash
slmr-bench hardware --mode quick --work-root runs
slmr-bench reproduce --profile quick --run-root runs/quick
slmr-bench bundle-results --run-root runs/quick
```

## Representative raw

```bash
slmr-bench hardware --mode representative-raw --work-root runs
slmr-bench reproduce --profile representative-raw \
  --data-root data/representative_raw \
  --run-root runs/representative-raw
slmr-bench bundle-results --run-root runs/representative-raw
```

## Semi-full

```bash
export SLMR_GPU_DEVICES=0
slmr-bench hardware --mode semi-full --work-root runs
slmr-bench reproduce --profile semi-full \
  --data-root data/datasets \
  --checkpoint-root checkpoints \
  --run-root runs/semi-full
slmr-bench bundle-results --run-root runs/semi-full
```

## Full

```bash
export SLMR_GPU_DEVICES=0
slmr-bench hardware --mode full --work-root runs
slmr-bench reproduce --profile full \
  --data-root data/datasets \
  --checkpoint-root checkpoints \
  --run-root runs/full
slmr-bench bundle-results --run-root runs/full
```

The Full paper gate is valid when the completed run reports
`paper_reproduction_status: PASS` and its environment/resource snapshot is
included for review.

Extension diagnostics are intentionally separate. Follow
[`EXTENSION_GUIDE.md`](EXTENSION_GUIDE.md), which requires explicit dataset,
model, and run roots and never downloads extension inputs.

# Extension validation

The authoritative workflow is
[`EXTENSION_GUIDE.md`](EXTENSION_GUIDE.md). Extensions have separate IDs,
seeds, manual inputs, output directories, and result namespaces. They cannot
replace a submitted-paper task, model, policy, seed, or result ID.

The bundled example adds UCI HTRU2, AdaBoost, a 15% budget, P2 concentration
1.5, and a 3:1 cost ratio.

Validate and plan:

```bash
slmr-bench extend validate extensions/htru2_adaboost.yaml
slmr-bench extend plan extensions/htru2_adaboost.yaml
```

Manually place `htru2.zip` at:

```text
extension-inputs/datasets/EXT-HTRU2-T1/downloads/htru2.zip
```

Run with all three explicit roots:

```bash
slmr-bench extend run extensions/htru2_adaboost.yaml \
  --data-root extension-inputs/datasets \
  --model-root extension-inputs/models \
  --run-root runs/extensions/htru2-adaboost
```

No extension dataset or model is downloaded by the artifact. Missing manual
files return `INPUT_REQUIRED` with the exact required destination.

The first run records the provider payload hash in `source_lock.json`. Copy
the independently reviewed hash into the YAML and rerun before treating the
extension output as scientific evidence.

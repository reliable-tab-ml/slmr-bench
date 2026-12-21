# Guide index

- [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md) covers the paper's Quick,
  Representative raw, Semi-full, and Full reproduction modes.
- [`EXTENSION_GUIDE.md`](EXTENSION_GUIDE.md) covers the implemented Dataset
  and Model extension modules with manually supplied inputs.
- [`SCHEMA.md`](SCHEMA.md) holds the computation formulas, the exception
  rules, and the interpretation rules: the basic conventions (observation
  policies, metrics, thresholds), RQ1 to RQ4, the case study, and the
  statistical procedures.
- The cards under `dataset_cards/` give, for each of the 22 tasks, the task
  documentation and the source, citation, and license of the dataset. A run
  writes the same cards: the partition stage joins the registry values of a
  task with its text under `dataset_cards/text/`.

`validate-track` is reproduction-only. Extension runs use the separate
`slmr-bench extend` namespace and cannot replace a submitted-paper result.

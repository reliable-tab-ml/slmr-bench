# Data and checkpoint access

No raw dataset or model checkpoint is distributed in this repository.

`configs/data_sources.json` lists the source, release mode, and license notice
for each task for the reader; the acquisition code enforces the filenames,
byte sizes and SHA-256 values in `configs/source_contracts.json`. Public
HTTP/API sources may be downloaded by the
artifact. Sources that require authentication, acceptance of terms, or whose
API is temporarily unavailable must be downloaded manually.

Inspect, fetch, and verify the complete input set with:

```bash
slmr-bench inputs status
slmr-bench inputs fetch
slmr-bench inputs verify
```

`status` is read-only. `fetch` downloads only sources whose public acquisition
mode permits it and never downloads Bosch M06. `verify` prepares inputs and
enforces the source contracts.
The default cache is `data/datasets/` below the package root; it is created
automatically. `--data-root` remains available only as an optional override.
All three commands print task-level provider URLs, filenames, destination
paths, sizes, SHA-256 values, and next actions; reading this guide is not
required to discover a missing input.

M04-T1 through M04-T5 and M05-T1 are automatic-first. Each reuses an exact
contract-matching cache file or attempts the public download. Transient
network errors receive at most three attempts. If OpenML or Mendeley still
cannot serve the payload, `fetch` prints a `MANUAL FALLBACK` block containing
the human-facing provider page, exact filename, task-specific `place at`
path, required bytes, SHA-256, verification command, and rerun instruction.
The same structured records are written to `manual_fallbacks` in the input
report. See `REPRODUCTION_GUIDE.md` for the complete M04/M05 table.

`M06-T1`, Bosch Production Line Performance, is always manual-only. The
artifact does not invoke the Kaggle CLI. The Bosch data and row-level outputs
derived from them are not part of this release; the data are obtained from
Kaggle under the competition rules. Users are responsible for reading those
rules and determining what use and redistribution they permit. Place the
exact three archives listed in `REPRODUCTION_GUIDE.md` below
`data/datasets/M06-T1/downloads/`. The final automatic-acquisition output
reports whether all three manual files were found and verified.

For an automatic-first manual fallback:

1. allow the automatic attempts to finish;
2. visit the provider page printed for the task;
3. accept any applicable terms and download the source archive;
4. retain the exact filename printed by the acquisition command;
5. place it in the printed task-specific destination;
6. rerun the same command; byte size and SHA-256 are checked before use.

Checkpoint provider repositories, filenames, sizes, and SHA-256 values are
listed in `configs/models.json`. The artifact downloads both pinned
checkpoints into `checkpoints/` below the package root and verifies them before
model loading. `--checkpoint-root` remains available only as an optional
override. Credentials must be supplied through the source provider's standard
tooling and must never be stored in this repository.

Acquire and check both checkpoints without starting an experiment:

```bash
slmr-bench inputs checkpoints
```

TabICL is publicly downloaded from `jingang/TabICL`. TabPFN is downloaded from
`Prior-Labs/tabpfn_2_5`. Its checkpoint is released under the TABPFN-2.5
License v1.1, which limits the model and its outputs to non-commercial use
(<https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE>).
The provider may require licence acceptance and Hugging Face authentication.
If so, accept the terms, run `hf auth login` or set `HF_TOKEN`, and rerun the
same command. Use `--status-only` for a download-free check.

Dataset licenses and provider terms remain controlling. Apache-2.0 applies to
the code only, and CC BY-NC 4.0 to the benchmark specification, the
documentation, and the reference results. The source, citation, and license
of each dataset are in `dataset_cards/`.

Extension inputs follow a different policy. Extension datasets and external
model files are never downloaded automatically and require explicit
`--data-root` and `--model-root` arguments. See `EXTENSION_GUIDE.md`.

# M02-T1 - APS Failure at Scania Trucks

- Family: `M02`
- Role: `industrial_primary`
- Evidence level: `B`
- Expected rows/features: `76000` / `170`
- Target: `class`
- Positive class: `APS-caused failure`
- Split: `S0` `official_test_evaluation` x `1`
- Release mode: `downloader_only`
- License: `Dual notice: UCI page CC BY 4.0; embedded description GPL notice`
- Source repository/id: `UCI` / `421`
- Frozen fingerprint: `9cec9a16f377f6fbf0f81219b7feac78b86d09b454bbf6ec2ab1cdc1dc059937`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider's description (`aps_failure_description.txt`) says that the data were collected from heavy Scania trucks in everyday use and that the attribute `class` separates two classes: the positive class (`pos` in the files) is a failure of a specific component of the air pressure system (APS), and the negative class (`neg`) is a truck with a failure of a component that is not related to the APS. It gives a training set of 60,000 examples (1,000 positive) and a test set of 16,000 examples, and says that the data are a subset of all available data, selected by experts. How the label was established: Not available. The benchmark uses this label as it is, under other value names: `pos` is stored as the registered positive class `APS-caused failure` and `neg` as `negative`, and the rows of both files are used (1,375 of 76,000 rows).
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy); the paper uses this task for its case study and describes it as a realistic costly-inspection context at a 1.81% base rate. We read the label as the result of an inspection that an operator would order for only a selected share of trucks. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the APS records were labelled under any of the observation policies that the benchmark injects; the policies are applied to the provider's fully labelled files. The case study of the paper covers only this task, so its harmful-action rate is an existence result for one task, not a benchmark-wide rate.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "APS Failure at Scania Trucks" (dataset 421, https://archive.ics.uci.edu/dataset/421), files `aps_failure_training_set.csv` and `aps_failure_test_set.csv`, DOI 10.24432/C51S51. The repository lists no individual creators (creator: Scania CV AB). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** Two notices, recorded here as the provider gives them. The UCI dataset page states CC BY 4.0 (anyone who shares or adapts the data must give appropriate credit). The description file `aps_failure_description.txt` and the header lines of both CSV files carry the notice `Copyright (c) <2016> <Scania CV AB>` together with a GNU General Public License notice, `either version 3 of the License, or (at your option) any later version`. We found no provider statement on how the two notices relate; anyone who passes the files on should keep these notices with them.
- **Requested citation:** The provider page states no dataset-specific citation request. The archived UCI dataset page referred to the repository's citation policy; the BibTeX below is the repository citation.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

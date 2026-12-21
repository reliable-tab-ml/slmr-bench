# M06-T1 - Bosch Production Line Performance

- Family: `M06`
- Role: `industrial_primary_restricted`
- Evidence level: `B`
- Expected rows/features: `1183747` / `968`
- Target: `Response`
- Positive class: `internal failure(1)`
- Split: `S3` `repeated_stratified_labeled_train` x `3`
- Release mode: `authenticated_downloader_only`
- License: `Kaggle Competition Terms`
- Source repository/id: `Kaggle` / `bosch-production-line-performance`
- Frozen fingerprint: `45c89fb42daaba6dfbdaa5d0042179effe873f4b42b1fda5622b5adf70950d54`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The Data page of the competition says that the data are measurements of parts as they move through Bosch's production lines, that each part has a unique `Id`, and that a part that fails quality control is marked by `Response` = 1; `train_numeric.csv` is the file that contains `Response`. The Overview page words the task as the prediction of "internal failures". How the label was established: by quality control, as the Data page says; which check this is: Not available. The benchmark uses this label as it is: target `Response`, positive class `internal failure(1)`, which is the provider's value 1 (6,879 of 1,183,747 rows, the rows of `train_numeric.csv`).
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label marks an internal failure on a production line, at the lowest base rate of the benchmark (0.58%). We read the task as a stand-in for a line in which the check that establishes this outcome is applied to only a selected share of units. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the Bosch records were labelled under any of the observation policies that the benchmark injects; the policies are applied to the labelled training file. The task has three split repeats, so its between-split variance rests on three splits and is not a precise estimate.

## Source, citation, and license

- **Source:** Kaggle, competition "Bosch Production Line Performance" (`bosch-production-line-performance`, https://www.kaggle.com/competitions/bosch-production-line-performance), archives `train_numeric.csv.zip`, `train_categorical.csv.zip` and `train_date.csv.zip`. No DOI is assigned. The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **Artifact acquisition:** Manual-only from the Kaggle provider; no automatic Kaggle request is made.
- **License:** Kaggle competition rules; the Data tab of the competition page gives the license as "Subject to Competition Rules".
- **Requested citation:** The competition page carries a citation block: Meg Risdal, Prasanth, RumiGhosh, soundar, Stefanie W., and Will Cukierski. Bosch Production Line Performance. https://www.kaggle.com/competitions/bosch-production-line-performance, 2016. Kaggle.
- The Bosch data and row-level outputs derived from them are not part of this release; the data are obtained from Kaggle under the competition rules. Users are responsible for reading those rules and determining what use and redistribution they permit.

```bibtex
@misc{risdal2016bosch,
  author       = {Risdal, Meg and {Prasanth} and {RumiGhosh} and {soundar} and W., Stefanie and Cukierski, Will},
  title        = {Bosch Production Line Performance},
  howpublished = {Kaggle. \url{https://www.kaggle.com/competitions/bosch-production-line-performance}},
  year         = {2016}
}
```

# M09-T1 - Steel Plates Faults

- Family: `M09`
- Role: `industrial_primary`
- Evidence level: `C`
- Expected rows/features: `1941` / `27`
- Target: `Other_Faults`
- Positive class: `other(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `198`
- Frozen fingerprint: `4e249590e8df3c57feab93444f5483fead1f8237b10240c20f9f8ba1cd4ff5c1`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The UCI page describes the data as faults of steel plates, classified into seven types, and lists seven binary target variables, one for each type; the provider file `Faults27x7_var` names them `Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps` and `Other_Faults`, and in `Faults.NNA` every row has exactly one of the seven set to 1. How the label was established: Not available. The benchmark label differs from the provider's label: it is one fault type against the other six, with target `Other_Faults` and positive class `other(1)` (673 of 1,941 rows); the rows of the six named fault types form the negative class.
- **Why selective label observation is plausible:** Registered evidence level C (mechanism stress): the task is used to exercise the observation mechanisms on a further process. No argument from the cost of obtaining this label is made.
- **What is not claimed:** We do not claim that the steel plate rows were labelled under any of the observation policies that the benchmark injects, or that this fault label is costly to obtain. The target is one of the provider's seven fault columns, and nothing is claimed for the other six.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Steel Plates Faults" (dataset 198, https://archive.ics.uci.edu/dataset/198/steel+plates+faults), file `Faults.NNA`, DOI 10.24432/C5J88N. Creators listed by the repository: M Buscema, S Terzi and W Tastle (2010). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The archived UCI dataset page asks users to state that the dataset was provided by Semeion, Research Center of Sciences of Communication, Via Sersale 117, 00128, Rome, Italy (www.semeion.it). This is a request to credit the providing institution, not a request to cite a paper. The BibTeX below is the repository citation.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

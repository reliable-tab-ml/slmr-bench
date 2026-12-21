# M07-T2 - Wine Quality - White

- Family: `M07`
- Role: `industrial_primary`
- Evidence level: `A`
- Expected rows/features: `4898` / `11`
- Target: `quality>=7`
- Positive class: `high quality(1)`
- Split: `S3` `repeated_stratified_shared_seed_family` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `186`
- Frozen fingerprint: `f85bdb8c677e990f597df6980aec17fb74dfeb8b641a9cf6c166355611f8388a`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider file `winequality.names` gives the label as the output variable `quality`, a score between 0 and 10 that is based on sensory data: the median of at least three evaluations made by wine experts, each of whom graded the wine between 0 (very bad) and 10 (very excellent). One row is one sample of the white variant of the Portuguese "Vinho Verde" wine (4,898 samples in `winequality-white.csv`), with eleven input variables from physicochemical tests. The benchmark label differs from the provider's label: the score is cut into the binary target `quality>=7`, which is 1 where `quality` is 7 or more and 0 otherwise, with positive class `high quality(1)` (1,060 of 4,898 rows); no row is dropped.
- **Why selective label observation is plausible:** Registered evidence level A (direct verification-cost anchor: the label rests on destructive, invasive, or expert verification). The label is derived from the provider's quality score, which we read as an expert assessment that would plausibly be made for only a selected share of the production. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the wines were assessed under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The binary label is the registered cut of the provider's score at 7, and nothing is claimed for other cuts.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Wine Quality" (dataset 186, https://archive.ics.uci.edu/dataset/186/wine+quality), file `winequality-white.csv`, DOI 10.24432/C56S3T. Creators listed by the repository: Paulo Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The file `winequality.names` shipped with the data and the archived UCI dataset page ask users to include this citation: Cortez, Cerdeira, Almeida, Matos and Reis (2009), "Modeling wine preferences by data mining from physicochemical properties", Decision Support Systems 47(4):547-553, doi:10.1016/j.dss.2009.05.016. The BibTeX below gives the requested paper and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@article{cortez2009wine,
  author  = {Cortez, Paulo and Cerdeira, Ant{\'o}nio and Almeida, Fernando and Matos, Telmo and Reis, Jos{\'e}},
  title   = {Modeling Wine Preferences by Data Mining from Physicochemical Properties},
  journal = {Decision Support Systems},
  volume  = {47},
  number  = {4},
  pages   = {547--553},
  year    = {2009},
  doi     = {10.1016/j.dss.2009.05.016}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

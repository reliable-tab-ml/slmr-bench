# M03-T1 - Cylinder Bands

- Family: `M03`
- Role: `industrial_primary`
- Evidence level: `B`
- Expected rows/features: `540` / `34`
- Target: `band_type`
- Positive class: `band`
- Split: `S2` `repeated_stratified_group` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `32`
- Frozen fingerprint: `33f7395ba5248e37b4ca92413fc3787384bbb6eaa0f9c96234bf4de37e661a59`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider's description (`bands.names`) gives the class attribute `band type`, the last of 40 attributes, with the values `band` and `no band` (written `noband` in `bands.data`), and relates the data to cylinder banding, a cause of process delays in rotogravure printing. It states 512 instances (200 band, 312 no band), while the file `bands.data` holds 540 records (228 `band`, 312 `noband`). How the label was established: Not available. What one row is: Not available. The benchmark uses this label as it is: target `band_type`, positive class `band` (228 of 540 rows, all records of the file).
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy). We read the label as a process outcome that is established by a check, which a process would plausibly apply to only a selected share of its output. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the Cylinder Bands rows were labelled under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. With 540 rows the task is a small, fully labelled testbed, not evidence of deployment representativeness.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Cylinder Bands" (dataset 32, https://archive.ics.uci.edu/dataset/32/cylinder+bands), file `bands.data`, DOI 10.24432/C50C7B. Creator listed by the repository: Bob Evans (1994). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The provider page states no dataset-specific citation request. The archived UCI dataset page referred to the repository's citation policy; the BibTeX below is the repository citation.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

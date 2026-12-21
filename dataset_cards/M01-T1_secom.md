# M01-T1 - SECOM

- Family: `M01`
- Role: `industrial_primary`
- Evidence level: `B`
- Expected rows/features: `1567` / `590`
- Target: `Pass/Fail`
- Positive class: `fail(1)`
- Split: `S1` `chronological` x `1`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `179`
- Frozen fingerprint: `4ed538b4e14a786b5a5a81e06bc7386bd80850d563f666c7b86d3e21523f0c0d`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider's description (`secom.names`) says that each example is "a single production entity" with its measured features, and that the label is a pass/fail yield result of in-house line testing, given in `secom_labels.data` together with the date and time of that test point. A pass is coded as -1 and a fail as 1, and the description counts 104 fails among 1,567 examples. The benchmark uses this label as it is: target `Pass/Fail`, positive class `fail(1)`, which is the provider's value 1 (104 of 1,567 rows); the provider's value -1 (pass) is the negative class.
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label is a pass/fail outcome of a manufacturing process. A pass/fail outcome has to be established by testing the unit, so a process that tests only a selected share of its units is a plausible setting. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the SECOM rows were labelled under any of the observation policies that the benchmark injects; every row carries its provider label, and the policies are applied to fully labelled data. The task is a small, fully labelled testbed, not evidence of deployment representativeness.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "SECOM" (dataset 179, https://archive.ics.uci.edu/dataset/179/secom), files `secom.data` and `secom_labels.data`, DOI 10.24432/C54305. Creators listed by the repository: Michael McCann and Adrian Johnston (2008). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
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

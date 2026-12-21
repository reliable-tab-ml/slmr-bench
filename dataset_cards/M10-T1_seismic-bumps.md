# M10-T1 - Seismic Bumps

- Family: `M10`
- Role: `industrial_primary`
- Evidence level: `C`
- Expected rows/features: `2584` / `18`
- Target: `class`
- Positive class: `next-shift hazard(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `266`
- Frozen fingerprint: `46f475e6ec1d1716ffbab76813d51737285d44b511e746c5a895a58de10cc3a9`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The header of the provider file `seismic-bumps.arff` gives the label as the decision attribute `class`: the value 1 ("hazardous state") means that a high energy seismic bump, that is, one with an energy higher than 10^4 J, was registered in the next shift, and the value 0 ("non-hazardous state") means that none occurred in the next shift. One row is a summary of the seismic activity in the rock mass within one shift (8 hours); the data come from two longwalls of a Polish coal mine. The label is established by what was registered in the following shift; the header does not describe the registration further. The benchmark uses this label as it is: target `class`, positive class `next-shift hazard(1)`, that is, the value 1 (170 of 2,584 rows).
- **Why selective label observation is plausible:** Registered evidence level C (mechanism stress): the task is used to exercise the observation mechanisms on a further process. No argument from the cost of obtaining this label is made.
- **What is not claimed:** We do not claim that the seismic records were labelled under any of the observation policies that the benchmark injects, or that this label is costly to obtain. Results on this task say nothing about safety decisions and must not be used to certify them.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Seismic Bumps" (dataset 266, https://archive.ics.uci.edu/dataset/266/seismic+bumps), file `seismic-bumps.arff`, DOI 10.24432/C5W902. Creators listed by the repository: Marek Sikora and Lukasz Wrobel (2010). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The header of `seismic-bumps.arff` ("Citation request") and the archived UCI dataset page ask for: Sikora and Wrobel (2010), "Application of rule induction algorithms for analysis of data collected by seismic hazard monitoring systems in coal mines", Archives of Mining Sciences 55(1):91-114 (DOI: Not available). The BibTeX below gives the requested paper and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@article{sikora2010seismic,
  author  = {Sikora, Marek and Wr{\'o}bel, {\L}ukasz},
  title   = {Application of Rule Induction Algorithms for Analysis of Data Collected by Seismic Hazard Monitoring Systems in Coal Mines},
  journal = {Archives of Mining Sciences},
  volume  = {55},
  number  = {1},
  pages   = {91--114},
  year    = {2010}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

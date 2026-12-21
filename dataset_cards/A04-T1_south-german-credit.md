# A04-T1 - South German Credit

- Family: `A04`
- Role: `cross_domain`
- Evidence level: `B`
- Expected rows/features: `1000` / `20`
- Target: `kredit`
- Positive class: `bad credit(0)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `522`
- Frozen fingerprint: `084f0df5290c504341b593bcb818e14e565680ba3c0e0395ee8f35bc1f0d3eee`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider file `codetable.txt` gives the label as the column `kredit` (variable name `credit_risk`) with the codes 0 = bad and 1 = good, and the UCI dataset page explains it as whether the credit contract has been complied with (good) or not (bad). The page describes the data as 700 good and 300 bad credits from 1973 to 1975, a stratified sample from actual credits in which bad credits are heavily oversampled; one row is one credit. How the label was established: Not available. The benchmark label differs from the provider's label: the provider codes good credit as 1 and bad credit as 0, while the benchmark takes bad credit as its positive class (label 1 where `kredit` in `SouthGermanCredit.asc` is 0, label 0 where it is 1), registered as `bad credit(0)` (300 of 1,000 rows); no row is dropped.
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label is a credit outcome. A credit outcome becomes known only through the follow-up of a granted credit, so a setting in which it is known for a selected share of cases is plausible. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the credit outcomes were recorded under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The task is a cross-domain check of whether the findings are specific to manufacturing, and its results must not be used to certify credit decisions.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "South German Credit" (dataset 522, https://archive.ics.uci.edu/dataset/522/south+german+credit), file `SouthGermanCredit.asc`, DOI 10.24432/C5X89F. The repository lists no creators; the archived dataset page names Ulrike Groemping (Beuth University of Applied Sciences Berlin) as the source. The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The archived UCI dataset page asks for: Groemping (2019), "South German Credit Data: Correcting a Widely Used Data Set", Report 4/2019, Reports in Mathematics, Physics and Chemistry, Department II, Beuth University of Applied Sciences Berlin. The same page lists the report among its relevant papers with the address http://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf. The BibTeX below gives the requested report and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@techreport{groemping2019sgc,
  author      = {Gr{\"o}mping, Ulrike},
  title       = {South German Credit Data: Correcting a Widely Used Data Set},
  institution = {Beuth University of Applied Sciences Berlin, Department II},
  type        = {Reports in Mathematics, Physics and Chemistry},
  number      = {4/2019},
  year        = {2019},
  url         = {http://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

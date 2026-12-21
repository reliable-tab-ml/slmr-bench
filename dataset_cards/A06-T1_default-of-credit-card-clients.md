# A06-T1 - Default of Credit Card Clients

- Family: `A06`
- Role: `cross_domain`
- Evidence level: `B`
- Expected rows/features: `30000` / `23`
- Target: `default payment next month`
- Positive class: `default(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `350`
- Frozen fingerprint: `7e1acc65d6b8f57d076510f808a78d2c8e99cae644a1db8dc043a580fc60a20a`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The downloaded archive holds only `default of credit card clients.xls`, whose last column is headed `Y` and `default payment next month`. The UCI dataset page describes this response variable as a binary default payment (Yes = 1, No = 0) in a study of customers' default payments in Taiwan; its explanatory variables are the amount of the given credit, gender, education, marital status, age, and the repayment status, bill amounts and payments of April to September 2005. How the label was established: Not available. What one row is: Not available (the page does not say; the dataset title speaks of credit card clients and each row of the file has an `ID`). The benchmark uses this label as it is: target `default payment next month`, positive class `default(1)` (6,636 of 30,000 rows).
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label is a payment default in the following month. We read the task as a stand-in for a setting in which this outcome is followed up for only a selected share of accounts. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the default outcomes were recorded under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The task is a cross-domain check of whether the findings are specific to manufacturing, and its results must not be used to certify credit decisions.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Default of Credit Card Clients" (dataset 350, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), file `default of credit card clients.xls`, DOI 10.24432/C55S3H. Creator listed by the repository: I-Cheng Yeh (2009). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The archived UCI dataset page asks for, and the current page lists as introductory paper: Yeh and Lien (2009), "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", Expert Systems with Applications 36(2):2473-2480, doi:10.1016/j.eswa.2007.12.020. The BibTeX below gives the requested paper and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@article{yeh2009default,
  author  = {Yeh, I-Cheng and Lien, Che-hui},
  title   = {The Comparisons of Data Mining Techniques for the Predictive Accuracy of Probability of Default of Credit Card Clients},
  journal = {Expert Systems with Applications},
  volume  = {36},
  number  = {2},
  pages   = {2473--2480},
  year    = {2009},
  doi     = {10.1016/j.eswa.2007.12.020}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

# A01-T1 - Mammographic Mass

- Family: `A01`
- Role: `cross_domain`
- Evidence level: `A`
- Expected rows/features: `961` / `4`
- Target: `severity`
- Positive class: `malignant(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `161`
- Frozen fingerprint: `e7f611e1d24dc4c61fa27259b5ec5019785bf8ec657ee94995f1ee5d78660dcf`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider file `mammographic_masses.names` gives the label as the attribute `Severity`, with the values benign = 0 and malignant = 1, and calls it the "ground truth" for 516 benign and 445 malignant masses that were identified on full field digital mammograms collected at the Institute of Radiology of the University Erlangen-Nuremberg between 2003 and 2006. One row is one mass lesion, described by a BI-RADS assessment, the patient's age and three BI-RADS attributes. How the label was established: Not available. The benchmark uses this label as it is: target `severity` (the sixth field of `mammographic_masses.data`, which has no header row), positive class `malignant(1)` (445 of 961 rows).
- **Why selective label observation is plausible:** Registered evidence level A (direct verification-cost anchor: the label rests on destructive, invasive, or expert verification). The provider-requested paper is on the prediction of breast cancer biopsy outcomes; we read the severity label as the result of a biopsy, an invasive examination that is carried out for only a selected share of patients. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the severity labels were obtained under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The task is a cross-domain check of whether the findings are specific to manufacturing, and its results must not be used to certify medical decisions.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Mammographic Mass" (dataset 161, https://archive.ics.uci.edu/dataset/161/mammographic+mass), file `mammographic_masses.data`, DOI 10.24432/C53K6Z. Creator listed by the repository: Matthias Elter (2007). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The archived UCI dataset page asks for: Elter, Schulz-Wendtland and Wittenberg (2007), "The prediction of breast cancer biopsy outcomes using two CAD approaches that both emphasize an intelligible decision process", Medical Physics 34(11):4164-4172, doi:10.1118/1.2786864. The BibTeX below gives the requested paper and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@article{elter2007mammo,
  author  = {Elter, M. and Schulz-Wendtland, R. and Wittenberg, T.},
  title   = {The Prediction of Breast Cancer Biopsy Outcomes Using Two {CAD} Approaches That Both Emphasize an Intelligible Decision Process},
  journal = {Medical Physics},
  volume  = {34},
  number  = {11},
  pages   = {4164--4172},
  year    = {2007},
  doi     = {10.1118/1.2786864}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

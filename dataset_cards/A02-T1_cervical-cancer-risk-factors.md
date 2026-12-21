# A02-T1 - Cervical Cancer Risk Factors

- Family: `A02`
- Role: `cross_domain`
- Evidence level: `A`
- Expected rows/features: `858` / `28`
- Target: `Biopsy`
- Positive class: `biopsy-positive(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `383`
- Frozen fingerprint: `9c53f6086931a9364b9e348c7d81d4374643acf2a7665f4625c391a1d76f46ec`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The downloaded archive holds only `risk_factors_cervical_cancer.csv`, without a description file. The UCI dataset page describes the data as demographic information, habits and historic medical records of 858 patients, collected at the Hospital Universitario de Caracas in Caracas, Venezuela (the file has 858 rows); it marks four boolean columns as target variables, `Hinselmann`, `Schiller`, `Cytology` (spelled `Citology` in the file) and `Biopsy`, and does not explain their values further. How the label was established: Not available. The benchmark uses one of these four provider targets as it is: target `Biopsy`, positive class `biopsy-positive(1)`, that is, the value 1 of this column (55 of 858 rows).
- **Why selective label observation is plausible:** Registered evidence level A (direct verification-cost anchor: the label rests on destructive, invasive, or expert verification). The target is the result of a biopsy, an invasive examination that would plausibly be carried out for only a selected share of patients; the benchmark keeps the other examination results (`Hinselmann`, `Schiller`, `Citology`) and the diagnosis columns out of the model inputs. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the biopsy results were obtained under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The task is a cross-domain check of whether the findings are specific to manufacturing, and its results must not be used to certify medical decisions.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Cervical Cancer Risk Factors" (dataset 383, https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors), file `risk_factors_cervical_cancer.csv`, DOI 10.24432/C5Z310. Creators listed by the repository: Kelwin Fernandes, Jaime Cardoso and Jessica Fernandes (2017). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The archived UCI dataset page asks for: Fernandes, Cardoso and Fernandes (2017), "Transfer Learning with Partial Observability Applied to Cervical Cancer Screening", IbPRIA 2017, LNCS, pp. 243-250, doi:10.1007/978-3-319-58838-4_27. The BibTeX below gives the requested paper and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@inproceedings{fernandes2017cervical,
  author    = {Fernandes, Kelwin and Cardoso, Jaime S. and Fernandes, Jessica},
  title     = {Transfer Learning with Partial Observability Applied to Cervical Cancer Screening},
  booktitle = {Pattern Recognition and Image Analysis (IbPRIA 2017)},
  series    = {Lecture Notes in Computer Science},
  pages     = {243--250},
  year      = {2017},
  doi       = {10.1007/978-3-319-58838-4_27}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

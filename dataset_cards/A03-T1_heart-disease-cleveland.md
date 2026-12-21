# A03-T1 - Heart Disease (Cleveland)

- Family: `A03`
- Role: `cross_domain`
- Evidence level: `A`
- Expected rows/features: `303` / `11`
- Target: `num>0`
- Positive class: `disease(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `45`
- Frozen fingerprint: `23a8e962a742ccc14a02d8a1c101d94c63b3b3d010e13a9706c80bc48919593d`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider file `heart-disease.names` gives the predicted attribute as `num`, the diagnosis of heart disease by angiographic disease status: the value 0 stands for less than 50% diameter narrowing and the value 1 for more than 50% diameter narrowing in any major vessel. The same file says that this field is integer valued from 0 (no presence of heart disease in the patient) to 4 and that experiments with the Cleveland database have distinguished presence (values 1 to 4) from absence (value 0); it does not describe the values 2 to 4 separately. One row is one patient; the Cleveland database has 303 rows, with 164, 55, 36, 35 and 13 rows for the values 0 to 4. The benchmark label differs from the provider's label: the five-valued `num` of `processed.cleveland.data` is turned into the binary target `num>0`, which is 1 where `num` is 1, 2, 3 or 4 and 0 where `num` is 0, with positive class `disease(1)` (139 of 303 rows); no row is dropped.
- **Why selective label observation is plausible:** Registered evidence level A (direct verification-cost anchor: the label rests on destructive, invasive, or expert verification). The label is a heart-disease diagnosis, which we read as resting on a clinical verification that would plausibly be carried out for only a selected share of patients. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the diagnoses were obtained under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. With 303 rows this is the smallest task of the benchmark and a controlled, fully labelled testbed; its results must not be used to certify medical decisions.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Heart Disease" (dataset 45, https://archive.ics.uci.edu/dataset/45/heart+disease), file `processed.cleveland.data`, DOI 10.24432/C52P4X. Creators listed by the repository: Andras Janosi, William Steinbrunn, Matthias Pfisterer and Robert Detrano (1989). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The file `heart-disease.names` shipped with the data (Publication Request) and the archived UCI dataset page ask that publications name the principal investigator of each contributing institution: Andras Janosi (Hungarian Institute of Cardiology, Budapest), William Steinbrunn (University Hospital, Zurich), Matthias Pfisterer (University Hospital, Basel) and Robert Detrano (V.A. Medical Center, Long Beach and Cleveland Clinic Foundation). The task uses the Cleveland file only; the request names all four. A related paper is Detrano et al. (1989), "International application of a new probability algorithm for the diagnosis of coronary artery disease", Am. J. Cardiol. 64(5):304-310, doi:10.1016/0002-9149(89)90524-9. The BibTeX below gives the UCI dataset record, whose creators are the four investigators, and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{uci_heart,
  author       = {Janosi, Andras and Steinbrunn, William and Pfisterer, Matthias and Detrano, Robert},
  title        = {Heart Disease},
  howpublished = {UCI Machine Learning Repository},
  year         = {1989},
  doi          = {10.24432/C52P4X}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

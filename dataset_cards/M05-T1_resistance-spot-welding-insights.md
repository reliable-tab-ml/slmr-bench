# M05-T1 - Resistance Spot Welding Insights

- Family: `M05`
- Role: `industrial_primary`
- Evidence level: `A`
- Expected rows/features: `495` / `12`
- Target: `Category`
- Positive class: `{Bad, Explode}`
- Split: `S3` `repeated_stratified_unit` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `Mendeley` / `rwh8kjzdch`
- Frozen fingerprint: `df91ba37b60fe1f0c5667dd3a1067c63b692522424d843785610bb076870f4be`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The Mendeley Data record describes the dataset as a record of the spot-welding process: input parameters, readings of current and force taken while the nugget forms, and the welding output, that is, the mechanical resistance and the nugget diameter "along with its corresponding classification". The file `Data_RSW.csv` holds the columns `PullTest (N)`, `NuggetDiameter (mm)` and `Category`, the last with the values `Good`, `Bad` and `Explode`; the record does not define these values. How the label was established: Not available. The benchmark label differs from the provider's label: the file has 4,186 rows, several readings for each `Sample ID`, and the benchmark keeps one row for each `Sample ID` (495 samples, each with a single `Category`), joins `Bad` (21) and `Explode` (31) into the positive class and takes `Good` (443) as the negative class (52 of 495 rows).
- **Why selective label observation is plausible:** Registered evidence level A (direct verification-cost anchor: the label rests on destructive, invasive, or expert verification). The source table also contains `PullTest (N)` and `NuggetDiameter (mm)`, which the benchmark keeps out of the model inputs together with the target; we read them as results of a verification of the weld that a process would carry out for only a selected share of welds. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the welds were verified under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. With 495 rows the task is a small, fully labelled testbed, not evidence of deployment representativeness.

## Source, citation, and license

- **Source:** Mendeley Data, "Resistance Spot Welding Insights: A Dataset Integrating Process Parameters, Infrared, and Surface Imaging" (dataset `rwh8kjzdch`, https://data.mendeley.com/datasets/rwh8kjzdch/2), version 2 (dated 2024-03-15), file `Data_RSW.csv`, DOI 10.17632/rwh8kjzdch.2. Creator: Luis Alonso Dominguez Molina. A later version 3 (dated 2025-01-20) exists; the benchmark uses version 2. The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0, as stated in the Mendeley Data record of version 2. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The dataset record lists no related publication. The dataset itself is cited by its versioned DOI, which is the standard of the platform.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{dominguez2024resistance,
  author       = {Dominguez Molina, Luis Alonso},
  title        = {Resistance Spot Welding Insights: A Dataset Integrating Process Parameters, Infrared, and Surface Imaging},
  howpublished = {Mendeley Data, V2},
  year         = {2024},
  doi          = {10.17632/rwh8kjzdch.2}
}
```

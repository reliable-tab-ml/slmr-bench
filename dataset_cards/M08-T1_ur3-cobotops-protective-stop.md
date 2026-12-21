# M08-T1 - UR3 CobotOps - Protective Stop

- Family: `M08`
- Role: `industrial_primary`
- Evidence level: `C`
- Expected rows/features: `7355` / `20`
- Target: `Robot_ProtectiveStop`
- Positive class: `stop(1)`
- Split: `S1` `chronological` x `1`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `963`
- Frozen fingerprint: `db02e4458e7395d467c427cf42500a9e00dbe0ec037b650f317319c7252b08a3`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The UCI page describes the data as multi-dimensional time-series data from a UR3 cobot (joint currents, temperatures and speeds, gripper current, operation cycle count, protective stops and grip losses), collected via the MODBUS and RTDE protocols, and lists `Robot_ProtectiveStop` as one of two binary target variables, the one that has missing values; it does not define the column further. In the file `dataset_02052023.xlsx`, one row is one time-stamped record and the column holds TRUE or FALSE. How the label was established: Not available. The benchmark label differs from the provider's label: the 54 rows without a recorded value of this column are left out, which leaves 7,355 of the 7,409 rows; the values themselves are unchanged, with target `Robot_ProtectiveStop` and positive class `stop(1)`, which is the provider's value TRUE (278 of 7,355 rows).
- **Why selective label observation is plausible:** Registered evidence level C (mechanism stress): the task is used to exercise the observation mechanisms on a further process. No argument from the cost of obtaining this label is made.
- **What is not claimed:** We do not claim that the robot records were labelled under any of the observation policies that the benchmark injects, or that a protective stop is costly to label; the policies are applied to fully labelled data.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "UR3 CobotOps" (dataset 963, https://archive.ics.uci.edu/dataset/963/ur3+cobotops), file `dataset_02052023.xlsx`, DOI 10.24432/C5J891. Creators listed by the repository: Marios Tyrovolas, Khurshid Aliev, Dario Antonelli and Chrysostomos Stylios (2024). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** The provider page states no dataset-specific citation request. The page lists an introductory paper: Tyrovolas, Stylios, Aliev and Antonelli (2024), "Leveraging Information Flow-Based Fuzzy Cognitive Maps for Interpretable Fault Diagnosis in Industrial Robotics", IFIP AICT, pp. 98-110, doi:10.1007/978-3-031-63851-0_6. The BibTeX below is the repository citation.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

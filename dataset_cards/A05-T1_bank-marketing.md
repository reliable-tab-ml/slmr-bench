# A05-T1 - Bank Marketing

- Family: `A05`
- Role: `cross_domain`
- Evidence level: `B`
- Expected rows/features: `45211` / `15`
- Target: `y`
- Positive class: `subscription yes(1)`
- Split: `S3` `repeated_stratified` x `10`
- Release mode: `raw_or_downloader`
- License: `CC BY 4.0`
- Source repository/id: `UCI` / `222`
- Frozen fingerprint: `10f47dba74b33ee86c2b33fcb6fca250b2fee75bd2d6f67de9efe81fd49313c4`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider file `bank-names.txt` (inside `bank.zip`) gives the label as the output variable `y`, which records whether the client has subscribed a term deposit (binary: "yes" or "no"). According to the file, the data come from direct marketing campaigns of a Portuguese banking institution that were based on phone calls, and often more than one contact to the same client was needed to find out whether the term deposit would be subscribed. The file calls the rows examples (45,211 in `bank-full.csv`, ordered by date from May 2008 to November 2010); each holds data on a client and on the last contact of the current campaign. The benchmark uses this label as it is: target `y`, positive class `subscription yes(1)`, that is, the value "yes" (5,289 of 45,211 rows).
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label is the outcome of a marketing contact. Such an outcome exists only for clients who are contacted, so a setting in which it is observed for a selected share of clients is plausible. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the clients in the provider data were contacted under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The task is a cross-domain check of whether the findings are specific to manufacturing.

## Source, citation, and license

- **Source:** UCI Machine Learning Repository, "Bank Marketing" (dataset 222, https://archive.ics.uci.edu/dataset/222/bank+marketing), file `bank-full.csv` inside `bank.zip` (45,211 rows), DOI 10.24432/C5K306. Creators listed by the repository: S. Moro, P. Rita and P. Cortez (2014). The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International), as stated on the UCI dataset page. Anyone who shares or adapts the data must give appropriate credit.
- **Requested citation:** Two requests. The file `bank-names.txt` shipped with the data used here asks for Moro, Laureano and Cortez (2011), "Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology", ESM'2011, pp. 117-121, EUROSIS (DOI: Not available; the file gives the address http://hdl.handle.net/1822/14838). The archived and the current UCI dataset pages name Moro, Cortez and Rita (2014), "A data-driven approach to predict the success of bank telemarketing", Decision Support Systems 62:22-31, doi:10.1016/j.dss.2014.03.001. The BibTeX below gives both papers and the repository citation that UCI asks for when several of its datasets are cited together.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@inproceedings{moro2011bank,
  author    = {Moro, S{\'e}rgio and Laureano, Raul and Cortez, Paulo},
  title     = {Using Data Mining for Bank Direct Marketing: An Application of the {CRISP-DM} Methodology},
  booktitle = {Proceedings of the European Simulation and Modelling Conference (ESM'2011)},
  pages     = {117--121},
  address   = {Guimar{\~a}es, Portugal},
  publisher = {EUROSIS},
  year      = {2011},
  url       = {http://hdl.handle.net/1822/14838}
}

@article{moro2014bank,
  author  = {Moro, S{\'e}rgio and Cortez, Paulo and Rita, Paulo},
  title   = {A Data-Driven Approach to Predict the Success of Bank Telemarketing},
  journal = {Decision Support Systems},
  volume  = {62},
  pages   = {22--31},
  year    = {2014},
  doi     = {10.1016/j.dss.2014.03.001}
}

@misc{kelly_uci,
  author       = {Kelly, Markelle and Longjohn, Rachel and Nottingham, Kolby},
  title        = {The {UCI} Machine Learning Repository},
  howpublished = {\url{https://archive.ics.uci.edu}}
}
```

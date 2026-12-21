# M04-T4 - Hazelnut 10.5 GHz

- Family: `M04`
- Role: `industrial_primary`
- Evidence level: `B`
- Expected rows/features: `2400` / `30`
- Target: `class`
- Positive class: `contaminated(1)`
- Split: `S3` `repeated_stratified_shared_family_assignment` x `10`
- Release mode: `downloader_only`
- License: `CC BY-SA family, exact version unspecified`
- Source repository/id: `OpenML` / `45539`
- Frozen fingerprint: `8208ff700172632e1126311551574042836c0b10bc718958900ff13c15c4a9b1`
- Stage 02 status: `complete`
- Blocked external reason: `None`

This card is public-safe metadata only. It does not contain raw rows, credentials,
checkpoint payloads, or restricted source data.

## Task documentation

- **Label as stated by the provider:** The provider's description (the header of the ARFF file, also shown in the OpenML record) says that each instance is one sample, a jar of cocoa-hazelnut spread with or without a contaminant inside, measured at 10.5 GHz, and that the last column, `class`, holds the class label as an integer. It counts 11 classes: the uncontaminated jars (1,200 instances) and ten contaminated classes (1,200 instances together) that differ in the contaminant (a cap-shaped piece of plastic with the dielectric constant of air, a big and a small plastic sphere, a glass fragment, a small metal sphere, a small triangular plastic fragment) and in its place (on the surface or in the middle of the spread). In the distributed file, `class` takes only the values 0 and 1 (1,200 rows each), so the ten contaminated classes are not told apart. The providers' article that announces the release of the five datasets on OpenML (Stitic, Urbinati, Di Guglielmo, Carloni and Casu, 2024, "Enhanced Machine-Learning Flow for Microwave-Sensing Systems for Contaminant Detection in Food", IEEE Transactions on AgriFood Electronics 2(2):181-189, doi:10.1109/TAFE.2024.3421238) says that the 1,200 contaminated jars are treated as the positive class and the 1,200 uncontaminated jars as the negative class of the binary problem. Numeric coding of the two classes: Not available (neither the description nor that article prints which of 0 and 1 is the positive class). How the label was established: the description says only where the contaminant was placed in the jar; further detail: Not available. The benchmark uses the `class` column of the file as it is: target `class`, positive class `contaminated(1)`, which is the value 1 (1,200 of 2,400 rows); taking the value 1 as the providers' positive (contaminated) class follows the usual coding and is the benchmark's reading of the file.
- **Why selective label observation is plausible:** Registered evidence level B (controlled operational proxy): the label states whether a sample is contaminated, and the provider-requested paper is on microwave sensing for food contaminant detection. We read the task as a stand-in for a line in which the sensor measurement is available for every sample while contamination is confirmed for only a selected share of samples. This is the benchmark authors' reading, not a statement of the data provider.
- **What is not claimed:** We do not claim that the Hazelnut rows were labelled under any of the observation policies that the benchmark injects; the policies are applied to fully labelled data. The five frequency bands come from one source and count as one family, in which this band is the registered primary task and the other four bands are within-family sensitivity tasks.

## Source, citation, and license

- **Source:** OpenML, dataset 45539, "Contaminant-detection-in-packaged-cocoa-hazelnut-spread-jars-using-Microwaves-Sensing-and-Machine-Learning-10.5GHz(Urbinati)" (https://www.openml.org/d/45539; registered here as "Hazelnut 10.5 GHz"), version 1, file id 22116507, uploaded on 2023-05-31 (creator: Luca Urbinati), MD5 checksum `8a7a5a73fe106610655ba1f7e463339f`. No DOI is assigned. The copy used is identified by the file name, size and SHA-256 pinned in `configs/source_contracts.json`.
- **License:** OpenML gives the license of this dataset as "CC BY-SA", without a version number; the ARFF header states no license (license version: Not available). Conditions that matter when sharing: attribution, and adapted row-level data may be shared only under the same (ShareAlike) terms.
- **Requested citation:** The citation field of the OpenML record names Urbinati, Ricci, Turvani, Tobon Vasquez, Vipiana and Casu (2020), "A Machine-Learning Based Microwave Sensing Approach to Food Contaminant Detection", ISCAS 2020, pp. 1-5, doi:10.1109/ISCAS45731.2020.9181293; the OpenML terms ask users to honor such requests. The ARFF header also points to Ricci, Stitic, Urbinati, Di Guglielmo, Tobon Vasquez, Carloni, Vipiana and Casu (2021), "Machine-Learning-Based Microwave Sensing: A Case Study for the Food Industry", IEEE Journal on Emerging and Selected Topics in Circuits and Systems 11(3):503-514, doi:10.1109/JETCAS.2021.3097699, for more information; that is a reference, not a citation request.
- **Redistribution:** The raw data are not part of this release; they are obtained from the provider.

```bibtex
@inproceedings{urbinati2020hazelnut,
  author    = {Urbinati, Luca and Ricci, Marco and Turvani, Giovanna and Tobon Vasquez, Jorge A. and Vipiana, Francesca and Casu, Mario R.},
  title     = {A Machine-Learning Based Microwave Sensing Approach to Food Contaminant Detection},
  booktitle = {2020 IEEE International Symposium on Circuits and Systems (ISCAS)},
  pages     = {1--5},
  year      = {2020},
  doi       = {10.1109/ISCAS45731.2020.9181293}
}
```

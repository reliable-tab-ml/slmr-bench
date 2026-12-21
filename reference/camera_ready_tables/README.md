# Reference values of the tables added in the camera-ready paper

Three tables of the camera-ready paper use values that are not in
`reference_results.zip`. The first two files were computed from the stored
predictions and observation masks of the submitted run; no model was
refitted. The third file records the size of the source tables.

| File | Paper table | Content |
|---|---|---|
| `09_realized_label_counts.csv` | Realized label counts (Table 9) | For each policy and budget: the mean number of observed labels and of observed positive labels, and the mean within-split standard deviation of each (20 draws per split; splits, tasks and families averaged with equal weight; 16 families). |
| `10_generator_sensitivity.csv` | Policy-score generator sensitivity (Tables 1 and 11, Appendix C) | Population means at the seven budgets below 100% for the two policy-score generators (C1, C5), with the full model roster (`all_models`) and with the generator left out of the roster (`generator_excluded`): AUPRC absolute distortion, model-selection regret, and threshold regret at the 10:1 cost ratio. The two tables print the 10% budget. The mean absolute difference between the two rosters over P2-P5 and the seven budgets gives the four values of Appendix C. The column `family_n` is the number of families behind each mean: 15 in eight P2 cells at the 2% and 5% budgets, 16 elsewhere. |
| `11_source_table_columns.csv` | Task inventory (Table 5), column `cols.` | The number of rows and columns of the source table of each of the 22 tasks. |

`scripts/make_assets.py` renders `tab_realized_counts.tex`,
`tab_generator.tex`, `tab_c5.tex` and the `cols.` column of
`tab_datasets.tex` from these files; the Quick track copies them next to the
extracted reference tables and checks the rendered tables against
`reference/paper_asset_contract.json`. A Full run computes the quantities of
the first two files in its aggregation stage (the additional statistics
`realized_label_counts` and `generator_comparison`). No command compares a
run against the values in this folder.

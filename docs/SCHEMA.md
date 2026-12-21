# Computation rules and definitions

The computation formulas, the exception rules and the interpretation rules of
the benchmark, as the released code computes them. Each section names the
module under `src/slmr_bench/` or the registry file under `protocol/configs/`
that holds its rules.

1. [Basic conventions](#basic-conventions)
2. [RQ1: scarcity and excess distortion](#rq1-scarcity-and-excess-distortion)
3. [RQ2: model-selection and threshold regret](#rq2-model-selection-and-threshold-regret)
4. [RQ3: winner stability and variance](#rq3-winner-stability-and-variance)
5. [RQ4: corrections](#rq4-corrections)
6. [Case study: from measurement to action (M02-T1)](#case-study-from-measurement-to-action-m02-t1)
7. [Statistical procedures and interpretation rules](#statistical-procedures-and-interpretation-rules)

## Basic conventions

### Symbols and units

| Symbol | Meaning |
|---|---|
| `u`, `f` | A task-split (one split of one task) and a dataset family (one or more tasks). |
| `i`, `N` | A row of the evaluation partition of a task-split, and the number of these rows. |
| `m`, `y_i`, `s_i` | A model, the label of row `i` (1 = positive) and the score of the model for it, clipped to [0, 1]. |
| `v_i` | The policy score of row `i`: the score of model C1, clipped to [0, 1]. The generator comparison repeats RQ1 and RQ2 with the score of model C5 for P2-P5. |
| `p`, `b`, `r` | An observation policy (P1-P5), a budget (the expected share of observed rows) and a draw of observed rows. |
| `pi_i` | The propensity: the probability that a draw observes row `i`. |
| `S`, `n`, `sum_S` | The rows that a draw observes, their number, and a sum over them. |
| `t`, `yhat_i` | A threshold, and the prediction: 1 when `s_i >= t`, else 0. |
| `TP`, `FP`, `FN`, `TN`, `rows` | The confusion counts of a set of rows at a threshold, and their sum. |
| `c`, `U_c` | A cost ratio in {1, 5, 10, 20} and the cost utility `U_c = -(c * FN + FP) / rows`. |
| `x` | A metric. |

The unit of aggregation is the family. A population value is the equal-weight
mean of the defined family values of a population (`populations` in
`protocol/configs/statistics.yaml`): benchmark-wide (`benchmark_wide_primary`,
all 16 families), industrial (`industrial_registered_subgroup`, M01-M10),
cross-domain (`cross_domain_validation`, A01-A06) and, in RQ1 and RQ2 only,
the operational anchor (`operational_anchor_descriptive`, M01-M05), reported
without a test.

### Identity of rows and results

| Rule | Statement |
|---|---|
| Rows | A row is identified by `task_id`, `split_id`, partition and a stable `row_id`, a prediction also by `model_id`. A prediction file must repeat the `row_id` sequence of its partition; comparisons join on keys, not on file order. |
| Results | Every row of a result table has a stable `result_id`. A Full run (the `full` track: all 177 task-splits with the nine models) is compared with the bundled result tables (`reference/reference_results.zip`) by `result_id`, after the two sets of semantic keys have been found equal. |
| `reference/result_semantic_registry.parquet` | Stores the primary or sensitivity role of each RQ2 result, which separates otherwise identical family keys. It holds no numerical result and is not used to compute an effect. |

### Partitions and model inputs

Code: `src/slmr_bench/stage02.py`. Registry: `protocol/configs/datasets.yaml`.

| Rule | Statement |
|---|---|
| Default fractions | The fractions 50 / 25 / 25 (train / validation / evaluation) are the default of the partition code; the registry gives fractions only where it sets them explicitly. |
| Stratified split | Within each class of a given number of rows, `round(number * train fraction)` rows go to train, `round(number * validation fraction)` rows to validation and the rest to evaluation (Python `round`: a half goes to the even integer). |
| Split seeds | A split takes the registered seed at its position among 101, 211, 307, 401, 503, 601, 701, 809, 907 and 1009; M06-T1, with three splits, uses the first three. For the seeds of models and draws and the registered bootstrap seeds see `docs/REPRODUCIBILITY.md`. |
| Shuffle key | In a repeated stratified split the shuffle of a class is keyed by a task identifier, the split index and the class. The five M04 tasks share one shuffle key (their reference task M04-T4) and the two M07 tasks share theirs (the family identifier). |
| Minimum class support | The registry declares `minimum_class_support`: 10 rows of each class in validation, 20 in evaluation. No code checks it. In the partitions of a Full run the smallest class count is 10 in validation and 21 in evaluation, so no split is below the declared minimum. |
| Model inputs | A model receives the columns of a partition file other than `row_id`, `partition`, the target and the columns listed under `exclude` for the task. |

### Observation policies and draws

Code: `src/slmr_bench/stage04.py`. Registry: `protocol/configs/policies.yaml`.

| Policy | Registered name | Propensity `pi_i` |
|---|---|---|
| P1 | `random_audit` | `b` |
| P2 | `stochastic_risk` | `clip(kappa * (v_i + eps), eps, 1)` |
| P3 | `stochastic_uncertainty` | `clip(kappa * (1 - abs(2 v_i - 1) + eps), eps, 1)` |
| P4 | `hybrid_random_risk` | `0.5 b + 0.5 pi_i(P2)` |
| P5 | `hybrid_random_uncertainty` | `0.5 b + 0.5 pi_i(P3)` |

| Rule | Statement |
|---|---|
| Scale | `eps = 1e-4`. `kappa` is one scale for a task-split, policy and budget, found by bisection so that the mean of `pi_i` over the `N` rows is `b`. P4 and P5 take the P2 and P3 propensities of the same budget. No propensity uses a label. |
| Draw | A draw observes row `i` when an independent uniform number is below `pi_i`, so the number of observed rows varies from draw to draw. |
| Budgets and draws | 20 draws for each policy and each of the budgets 1, 2, 5, 10, 20, 30 and 50%. At the 100% budget every row is observed and `pi_i = 1`. |
| Sharing and redrawing | A draw is shared by the nine models. An empty or single-class draw is kept and not redrawn. |

### Metrics and thresholds

Code: `src/slmr_bench/stage05.py`. Registry: `protocol/configs/metrics.yaml`.
A metric is computed on a set of rows: all `N` rows give the reference value
(full labels), the rows `S` of a draw the observed value.

| Metric | Value | Undefined when |
|---|---|---|
| `auprc` | `sum_k (R_k - R_(k-1)) P_k` over the distinct score levels `k` from the highest down; `P_k` and `R_k` are the precision and recall of the rows scored at level `k` or above, `R_0 = 0` | No positive row. |
| `auroc` | `(A - n1 (n1 + 1) / 2) / (n1 * n0)`; `A` is the sum of the ranks of the positive rows by ascending score (tied rows share their mean rank), `n1` and `n0` the numbers of positive and negative rows | One class only. |
| `recall` | `TP / (TP + FN)` | No positive row. |
| `precision` | `TP / (TP + FP)` | No predicted positive. |
| `specificity` | `TN / (TN + FP)` | No negative row. |
| `f1` | `2 TP / (2 TP + FP + FN)` | Zero denominator. |
| `balanced_accuracy` | `(TP / (TP + FN) + TN / (TN + FP)) / 2` | One class only. |
| `mcc` | `(TP * TN - FP * FN) / sqrt((TP + FP) (TP + FN) (TN + FP) (TN + FN))` | Zero denominator. |
| `brier` | The mean of `(s_i - y_i)^2` | - |
| `ece10` | Over ten equal-width score bins (bin `min(9, floor(10 * s_i))`, empty bins skipped): the sum of the share of rows in a bin times `abs(mean score - positive rate)` of the bin | - |
| `log_loss` | The mean of `-(y_i log(s_i) + (1 - y_i) log(1 - s_i))`, with `s_i` clipped to [1e-15, 1 - 1e-15] | - |
| `missed_detection_rate` | `FN / (TP + FN)` | No positive row. |
| `false_alarm_rate` | `FP / (FP + TN)` | No negative row. |
| `cost_utility_1`, `cost_utility_5`, `cost_utility_10`, `cost_utility_20` | `U_c` for `c` = 1, 5, 10 and 20 | - |

| Rule | Statement |
|---|---|
| Direction | Higher is better except for `brier`, `ece10`, `log_loss`, `missed_detection_rate` and `false_alarm_rate`. Every metric is undefined on an empty set of rows. |
| Use | The 17 metrics are computed for every model and draw; RQ1, RQ3 and RQ4 use the four primary metrics `auprc`, `recall`, `brier` and `cost_utility_10`. |
| Threshold of RQ1 and RQ2 | For each task-split and model, the threshold that maximises `U_10` on the validation partition, searched over the grid `G`; a tie goes to the smallest threshold. Reference and observed values use it. |
| Grid `G` | 0, 0.01, ..., 1 joined with the 21 quantiles (0, 0.05, ..., 1) of the validation scores of the model (and with 0.5, which is already one of the fixed points). |
| Fixed threshold | 0.5 in RQ4, in its reference-inclusion diagnostic, and in the recall and cost-utility rows of the RQ3 variance diagnostic. |

## RQ1: scarcity and excess distortion

Code: `src/slmr_bench/stage05.py` (values of a model and draw) and
`src/slmr_bench/stage09.py` (family and population values).

| Quantity | Rule |
|---|---|
| Signed distortion | Direction-adjusted: `reference - observed` for a metric where higher is better, `observed - reference` for one where lower is better. A positive value means that the observed value is worse than the reference. Undefined when either value is. |
| Absolute distortion | The absolute value of the signed distortion. |
| Excess distortion | The absolute distortion of a policy minus the absolute distortion of P1 for the same model, budget, draw number and metric. It is defined only when both are defined, so an average of excess values can differ from the difference of two averaged absolute distortions. |
| `distortion` in the result tables of the `supplementary` option (the additional sensitivity analyses) | `observed - reference` for every metric, without direction adjustment. |
| Family value | For a policy, budget and metric, a chain of means over the defined values: models within a draw, draws within a split, splits within a task, and the primary tasks within a family. |
| Primary tasks | Every task is primary except in M04, whose primary task is M04-T4; its other four tasks form a separate sensitivity row. This restriction applies to RQ1 and RQ2 only: RQ3 and RQ4 use all five M04 tasks. |
| Undefined family value | The family has no row for that cell in the RQ1 table, and a population mean covers one family fewer. |

In the bundled RQ1 table (`03_rq1_distortion_results.csv` in that archive)
M01 has no AUPRC or recall absolute-distortion row for P2 at the 2% and 5%
budgets, and no excess row for P2 at 1%, 2% and 5% or for P4 and P5 at 1%, so
the benchmark-wide means of these cells cover 15 families.

## RQ2: model-selection and threshold regret

Code: `src/slmr_bench/stage05.py` (values of a draw) and
`src/slmr_bench/stage09.py` (family and population values).

| Quantity | Rule |
|---|---|
| Winner | For a set of rows and a selection metric, the model with the best value. An undefined value ranks last; an exact tie goes to the smaller model identifier; there is no winner when no model has a defined value. |
| Model-selection regret | For a draw: the reference value of the selection metric of the reference winner (all `N` rows) minus that of the observed winner (rows `S`). The selection metric is `auprc`; `cost_utility_10` is a sensitivity. |
| Threshold regret | For a model, a draw and `c`: `U_c` on all `N` rows at `t_ref` minus `U_c` on all `N` rows at `t_obs`, not below 0. `t_ref` maximises `U_c` on all `N` rows and `t_obs` on the rows `S`, both over the grid `G` of the model, a tie going to the smallest threshold. `c = 10` is primary; 1, 5 and 20 are sensitivities. |
| Undefined value | Model-selection regret when a draw has no observed winner; threshold regret when a draw observes no row. |
| Family value | As in RQ1; model-selection regret has one value for a draw and so no mean over models. A negative value is set to 0, and every value at the 100% budget is 0. A family without a defined value keeps its row in the RQ2 table, with an empty effect. |

## RQ3: winner stability and variance

Code: `src/slmr_bench/stage07.py` (family values; the stability stage below)
and `src/slmr_bench/paper_results.py` (population values). `u in f` runs over
the splits of all tasks of the family. `d(u, m, r)` is the signed distortion
of metric `x`, recomputed with the threshold 0.5 for recall and cost utility;
a draw is valid when the observed metric is defined.

| Quantity | Definition | Defined when |
|---|---|---|
| `winner(u, p, b, r)` | The observed `auprc` winner of the draw, as in RQ2. | At least one model has a defined AUPRC; otherwise the draw is left out. |
| `St_draw(u, p, b)` | `max_m #{r : winner = m} / n_r`, with `n_r` the number of draws that have a winner. | `n_r >= 1`. |
| `modal(u, p, b)` | The most frequent winner over the draws; a tie goes to the model that occurs first in the order of `mask_id` (the text identifier of a draw). | `n_r >= 1`. |
| `St_split(f, p, b)` | `max_m #{u in f : modal = m} / n_u`, with `n_u` the number of task-splits that have a modal winner. | `n_u >= 2`; never for M01, M02 and M08. |
| `V_draw(f, p, b, x)` | The mean over `u in f` and `m` of the sample variance of `d(u, m, r)` over the valid draws. | Units with at least 16 valid draws enter the mean. |
| `V_split(f, p, b, x)` | The sample variance over `u in f` of `dbar(u)`, the mean over `m` of the mean of `d(u, m, r)` over the valid draws. | At least two task-splits with a value; never for M01, M02 and M08. |
| Split share | `V_split / (V_draw + V_split)`; the draw share is 1 minus the split share. | Both components defined and their sum positive. |

The family value of `St_draw` is the mean of its task-split values. A
population value of `St_draw` or `St_split` is the mean over the families
that have a value: 16 benchmark-wide, 10 industrial and 6 cross-domain
families for `St_draw` (15 and 9 for P2 at the 2% and 5% budgets, where M01
has no draw with a winner), and 13, 7 and 6 for `St_split`. It is clipped to
[0, 1], like its interval; at the 100% budget the population value of
`St_draw` is 1. The variance diagnostic is reported for a family, with the
split share as its effect, and has no population value.

`protocol/configs/statistics.yaml` registers floors under `evaluability`. The
main computation applies them as follows.

| Registered floor | Where the main computation applies it |
|---|---|
| 16 valid draws of 20 (`mask_min_complete`) | `V_draw` only: a task-split and model with fewer than 16 valid draws has no within-draw variance. Not applied to RQ1, RQ2, RQ4, or to winner stability. |
| 70% of the splits of a task (`split_complete_fraction`) | Not applied by the main computation. |
| Family minimum, 13 of 16 and 8 of 10 (`within_mask_endpoint_floors`) | A pass criterion of the stability stage: the stage is blocked when fewer families have a `V_draw` in at least one cell. It does not remove a reported value. |
| Family minimum for split-dependent endpoints, 11 of 13 and 6 of 7 (`split_dependent_eligible_sets`) | The same kind of pass criterion, counted over the families that have a `V_split` and a `St_split` in at least one cell. The single-split families M01, M02 and M08 have no across-split value. |

## RQ4: corrections

Code: `src/slmr_bench/stage06.py`. Method names:
`protocol/configs/corrections.yaml`. For one model and one draw, every method
uses the threshold 0.5 in `yhat_i`; `w_i` is the weight of an observed row
and `D` a divisor.

| Method | Weight `w_i` | Divisor `D` |
|---|---|---|
| `observed_only` | `1` | `sum_S w_i` |
| `ipw_ht` (Horvitz-Thompson) | `1 / pi_i` | `N` |
| `hajek_snipw` (Hájek) | `1 / pi_i` | `sum_S w_i` |
| `clipped_ipw_20`, `clipped_ipw_100` | `min(1 / pi_i, 20)`, `min(1 / pi_i, 100)` | `N` |
| `estimated_propensity` | `1 / clip((o_g + 1) / (n_g + 2), 1e-4, 1)` | `N` |

For `estimated_propensity`, `g` is the bin of the row among 20 equal-width
bins of `v_i`, `n_g` the number of rows of the evaluation partition in the
bin and `o_g` the number of observed ones. The label is not an input.

`score_bin_expected_value` completes the labels instead of weighting:
`z_i = y_i` for an observed row and `z_i = q_h` otherwise, where `h` is the
bin of the row among 20 equal-width bins of `s_i`,
`q_h = (a_h + 0.5) / (o_h + 1)` for a bin with `o_h > 0` observed rows, `a_h`
of them positive, and `q_h = (a + 0.5) / (n + 1)` for a bin without one, with
`a` the number of observed positives.

| Metric | Weighted methods (sums over `S`) | `score_bin_expected_value` (sums over all `N` rows) |
|---|---|---|
| Recall | `sum w_i y_i yhat_i / sum w_i y_i` | `sum z_i yhat_i / sum z_i` |
| Brier score | `sum w_i (s_i - y_i)^2 / D` | `sum (z_i (s_i - 1)^2 + (1 - z_i) s_i^2) / N` |
| 10:1 cost utility | `-sum w_i (10 y_i (1 - yhat_i) + (1 - y_i) yhat_i) / D` | `-sum (10 z_i (1 - yhat_i) + (1 - z_i) yhat_i) / N` |
| AUPRC | The `auprc` sum with `P_k = sum_(j<=k) w_j y_j / sum_(j<=k) w_j` and `R_k = sum_(j<=k) w_j y_j / sum w_i y_i` | The same with `w_i = 1` and `z_i` in place of `y_i`. |

| Rule | Statement |
|---|---|
| AUPRC levels | `j <= k` takes the rows down to level `k`. The levels are the distinct scores when `n <= 10,000`, and the non-empty ones of 200 equal-width score bins (bin `min(199, floor(200 * s_i))`) when `n > 10,000` and always for `score_bin_expected_value`. |
| Divisor | Recall and AUPRC do not depend on `D`, so `ipw_ht` and `hajek_snipw` differ only for the Brier score and the cost utility. |
| Undefined value | Every value without an observed row; the weighted recall and AUPRC also without an observed positive. |
| Errors | The observed error is `abs(observed - reference)` and the corrected error `abs(corrected - reference)`. The reference is the metric on all `N` rows and the observed value the unweighted metric on `S`, both with the threshold 0.5 and the `auprc` of the basic conventions. |
| `error_delta` | The observed error minus the corrected error; a positive value means that the correction reduced the error. At the 100% budget every method returns the reference. |
| Correction eligibility | A draw is flagged `correction_eligible` when it is a draw of the main computation, its policy is registered as deployable, correction-eligible and without label access (P1-P5), and every logged `pi_i` is finite and positive. |
| Use of eligibility | The corrections are computed for every draw, and a draw that is not eligible blocks the correction stage. The registry marks the deterministic-stress and oracle policies of the `supplementary` option as not correction-eligible. |
| Worse record | A record (one model, draw, metric and method) is `worse` when `error_delta < 0` and `improved` when `error_delta > 0`. |
| Diagnostics | For each task-split, policy, budget, metric and method a Semi-full or Full run writes the median and the 1-99% trimmed mean of the error deltas, the improvement and worse rates, and the means of the effective-sample-size share, the 99th weight percentile and the clipped share to `correction_diagnostics/` beside the correction tables of the run (`setup/run/derived/stage06/`). The diagnostic columns of the RQ4 result table are empty. |
| Family value | For a policy, budget, metric and method, the 1-99% trimmed mean of the pooled error deltas of all records of the family (no trimming below ten values). Code: `src/slmr_bench/paper_results.py`. |
| Population value | The equal-weight mean of the family values, with the family bootstrap interval of the last section. For `cross_domain_validation` the value is a contrast, the mean of the industrial families minus the mean of the cross-domain families, and the interval bounds repeat it. |
| Worse rate | Counted over cells: the benchmark-wide population values of the six methods other than `observed_only`, for every policy, budget below 100% and primary metric. A cell is worse when its `support_status` is `negative`; the rate is the share of worse cells, overall and for a method or a metric. |

Reference-inclusion diagnostic (`src/slmr_bench/stage07.py`):

| Element | Rule |
|---|---|
| Scope | `observed_only`, `hajek_snipw`, `clipped_ipw_20` and `clipped_ipw_100` at the 5, 10, 20 and 50% budgets. |
| Range | Percentiles (2.5 to 97.5, and 5 to 95) of 500 normal draws around the estimate with scale `max(abs(estimate - reference), 1e-6) / sqrt(n_eff)`, `n_eff = max(1, n * max(0.01, ess))`, `ess = (sum_S w_i)^2 / (N * sum_S w_i^2)`. |
| Estimate | The corrected value, or the uncorrected one when that is undefined; a record without an estimate counts as not containing the reference. |
| Diagnostic | The share of records whose range contains the reference value, computed for each task-split and then averaged over the 177 task-splits with equal weight (not with equal family weight). The construction uses the reference value, so it is not a confidence interval. |

## Case study: from measurement to action (M02-T1)

Code: `src/slmr_bench/stage08.py` (records) and
`src/slmr_bench/generator_sensitivity.py` (harmful share). Registry:
`end_to_end_case_study` in `protocol/configs/extensions.yaml`. The case uses
the single split of M02-T1 and the nine models in the order C1-C7, F1, F2; it
is not computed for M06-T1. The end-to-end result table has 12,001 rows:
12,000 records of M02-T1 and one row for M06-T1 (`E2E-BOSCH-NA-000001`,
`action_status` `not_evaluable_bosch_case_study`) that holds no value.

| Element | Rule |
|---|---|
| W1 and W2 | Within each class the rows of the evaluation partition are shuffled with the registered seed `w1_w2_seed`; the first half (rounded down) is W1 and the rest W2. W2 labels are not used for any selection. |
| Threshold search | The threshold that maximises `U_c` on a set of rows, searched over 0, 0.01, ..., 1 joined with the 21 quantiles (0, 0.05, ..., 1) of the scores of those rows; a tie goes to the smallest threshold. |
| Grid of the search | Its quantiles come from the rows that are searched (the validation partition for `t0`, the evidence for a candidate), whereas the grid `G` of RQ1 and RQ2 always takes them from the validation scores. |
| Initial state | `m0` is the first model whose validation AUPRC is within 0.005 of the largest; `t0(m, c)` is the threshold of model `m` searched on the validation partition. |
| Evidence | For a policy, a budget (5, 10 or 20%) and a draw: `selective_observed`, the rows of the draw of the main computation that lie in W1; `same_budget_random_audit`, those of the P1 draw of the same budget and draw number; `full_W1_oracle`, all rows of W1 (not deployable). |
| Abstention | When the evidence is empty or holds a single class, a candidate keeps `m0` and `t0(m0, c)`, with `abstained` set and the status `abstain_keep_no_action`. |
| Scoring | Every record is scored by `U_c` on W2. `utility_change` is the W2 utility of the record minus that of `no_action` for the same `c`; `harmful_action` is `utility_change < 0`, so an abstention is not harmful. |
| `oracle_action_regret` | The largest W2 utility among the three candidates chosen on `full_W1_oracle` for the same `c`, minus the W2 utility of the record. It can be negative. |
| Harmful share | The records with `harmful_action` divided by all candidate records of a group (every `action_type` except `no_action`, abstentions included); a group is, for example, one evidence source over all policies, budgets, draws and cost ratios. |

| `action_type` | Model | Threshold |
|---|---|---|
| `no_action` (baseline) | `m0` | `t0(m0, c)` |
| `threshold_only` | `m0` | Searched on the evidence. |
| `model_only` | The first model whose AUPRC on the evidence is within 0.005 of the largest. | `t0(m, c)` of that model. |
| `joint_model_threshold` | The model with the largest `U_c` on the evidence at its own searched threshold; an exact tie keeps the earlier model. | That threshold. |

## Statistical procedures and interpretation rules

Code: `src/slmr_bench/stage09.py` (RQ1, RQ2) and
`src/slmr_bench/paper_results.py` (RQ3, RQ4 and the result tables). Registry:
`protocol/configs/statistics.yaml`.

| Procedure | Rule |
|---|---|
| Family bootstrap interval | 5,000 resamples. A resample draws, with replacement, as many of the defined family values of a population as there are, and takes their mean; the interval runs from the 2.5th to the 97.5th percentile of these means. A single family value gives an interval of that value. |
| Sign-flip test | For a population value of RQ1 or RQ2 with at least two family values (not for the operational anchor). Values within 1e-12 of zero are dropped; the p-value is the share of the sign assignments of the remaining absolute values whose absolute mean is at least the observed one. |
| Sign assignments | All of them are enumerated up to 1,000,000, which covers 16 families; beyond that 5,000 random assignments are used. |
| RQ3 test | A population value of `St_draw` or `St_split` is tested against 0.5 by the same test on the family values minus 0.5. RQ4 has an interval and no test. |
| Benjamini-Hochberg | q-values are computed within five groups of tests: one each for absolute distortion, excess distortion, `auprc` model-selection regret and 10:1 threshold regret, and one for all other tests (the sensitivities of RQ2 and the RQ3 tests). A group pools the three tested populations and all policies, budgets and metrics. |
| Other stored values | The intermediate population table of `stage09.py` computes the fifth group without the RQ3 tests; the result tables use the q-values of the five groups as stated. A Wilcoxon signed-rank p-value is stored where it is defined and enters no flag. |

| Flag | RQ1 and RQ2 (population values) | RQ3 (population values of `St_draw` and `St_split`) | RQ4 (population values) |
|---|---|---|---|
| `practical_flag` | `abs(effect) >= 0.01` (also set on family values) | `effect >= 0.8` | `abs(effect) >= 0.01` |
| `statistical_flag` | `q <= 0.05` | `q <= 0.05` | The interval excludes zero. |
| `support_status` is `supported` when | The practical flag holds and the interval excludes zero. | The practical flag holds and the lower bound is above 0.5. | Both flags hold. |

| Rule | Statement |
|---|---|
| One condition only | The status is `practical_only` or `statistical_only`. In RQ1, RQ2 and RQ3 the status uses the bootstrap interval, not `statistical_flag`. |
| Family rows of RQ1 and RQ2 | A family value has no interval, test or `statistical_flag`. Its status follows the value alone, whatever the practical flag: in RQ1 `sanity_check_zero` when `abs(effect) <= 1e-12`, `negative` below zero, otherwise `supported`; in RQ2 `sanity_check_zero` or `supported`, and `supported` also for an empty effect. |
| `negative` and `heterogeneous` | Assigned first: in RQ1 and RQ2 a population value below zero is `negative` and one whose family values have both signs is `heterogeneous`; in RQ4 a value below zero by more than 1e-12 is `negative`. |
| RQ4 contrast | For `cross_domain_validation` the interval is the value itself, so the statistical flag only says that the contrast is not zero. |
| Registered practical values | The practical flag of RQ1 and RQ2 uses 0.01 for every endpoint; the endpoint-specific values under `interpretive_flags_not_success_gates` in `protocol/configs/metrics.yaml` are not applied. |

These thresholds interpret a result. Whether a rerun matches the bundled
result tables is decided by a different set of numbers, the tolerances of
`docs/NUMERICAL_REPRODUCIBILITY.md`.

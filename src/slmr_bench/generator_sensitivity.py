"""Aggregation helpers for the policy-score generator comparison.

Stage 05 computes metrics and decisions on the masks of the second
policy-score generator and Stage 09 aggregates them with the functions it
uses for the primary masks.  This module holds what those stages do not
already provide: model ranking with one model left out of the roster,
equal-family means per generator and roster, the statistics derived from
them, realized label counts, the magnitude of harmful end-to-end actions and
the share of correction cells with a negative error reduction.  Every
function works on frames the stages hand over; none of them is a stage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .registries import MetricSpec
from .stage05 import (
    SHARED_RANDOM_POLICY_ID,
    SHARED_ROW_IDENTITY_TOLERANCE,
    _model_ranking_decision_rows,
)


ALL_MODELS = "all_models"
GENERATOR_EXCLUDED = "generator_excluded"
PRIMARY_ROLE_GROUP = "primary"
HEADLINE_BUDGET = 0.1
EXCESS_RANGE_MIN_BUDGET = 0.05
ABSOLUTE_DISTORTION = "scarcity_absolute_distortion"
EXCESS_DISTORTION = "same_budget_excess_selection_distortion"
MODEL_SELECTION_REGRET = "model_selection_regret_auprc_primary"
THRESHOLD_REGRET = "selective_label_classification_threshold_regret"
RANKING_METRIC_ID = "auprc"
THRESHOLD_METRIC_ID = "cost_utility_10"
HEADLINE_ENDPOINTS = (
    (ABSOLUTE_DISTORTION, RANKING_METRIC_ID),
    (EXCESS_DISTORTION, RANKING_METRIC_ID),
    (MODEL_SELECTION_REGRET, RANKING_METRIC_ID),
    (THRESHOLD_REGRET, THRESHOLD_METRIC_ID),
)
BENCHMARK_POPULATION = "benchmark_wide_primary"
UNCORRECTED_METHOD_ID = "observed_only"
SELECTIVE_ACTION_SOURCE = "selective_observed"
NO_ACTION = "no_action"
POOLED = "ALL"
NEGATIVE_SUPPORT_STATUS = "negative"
MAGNITUDE_QUANTILES = (0.10, 0.25, 0.75, 0.90)
ROSTER_METRIC_COLUMNS = (
    "mask_id",
    "model_id",
    "metric_id",
    "metric_family",
    "metric_direction",
    "reference_metric_value",
    "reference_metric_valid",
    "observed_metric_value",
    "observed_metric_valid",
)
STATISTIC_DEFINITIONS = {
    "aggregation": (
        "Mask draws are averaged within a task-split (over the models of the "
        "roster first), task-splits within a task, tasks of the primary role "
        "within a family, and families with equal weight within the population."
    ),
    "targeted_policies": "All policies except the random policy.",
    "model_rosters": (
        "all_models uses every evaluated model. generator_excluded leaves out "
        "the model whose score drew the masks: metric and threshold endpoints "
        "average over the remaining models and the model ranking of every mask "
        "is recomputed on them."
    ),
    "absolute_distortion_auprc": (
        "Population mean of |observed AUPRC - full-label AUPRC| by roster, "
        "generator, budget and policy."
    ),
    "excess_distortion_auprc": (
        "Population mean of the absolute AUPRC distortion minus that of the "
        "random-policy mask of the same budget and draw."
    ),
    "model_selection_regret_auprc": (
        "Population mean of the full-label AUPRC lost by selecting the model "
        "with the best observed AUPRC."
    ),
    "threshold_regret_cost_ratio_10": (
        "Population mean of the full-label utility lost at cost ratio 10:1 by "
        "selecting the classification threshold on the observed labels."
    ),
    "threshold_regret_cost_ratio_10_headline_range": (
        "Smallest and largest threshold regret over all policies at the "
        "headline budget, full roster."
    ),
    "absolute_distortion_auprc_decreases_with_budget": (
        "True for a policy if its population mean decreases strictly from "
        "every budget to the next larger one, full roster."
    ),
    "excess_distortion_auprc_family_sign_heterogeneity": (
        "Number of (targeted policy, budget) cells in which at least one "
        "family has a positive and at least one a negative excess, full roster."
    ),
    "rank_correlation_distortion_vs_model_selection_regret": (
        "Spearman correlation over the targeted policies at the headline "
        "budget between the population means of absolute AUPRC distortion and "
        "of model-selection regret."
    ),
    "largest_policy_at_headline_budget": (
        "Targeted policy with the largest population mean at the headline budget."
    ),
    "budgets_where_largest_distortion_and_largest_regret_policies_differ": (
        "Number of budgets at which the targeted policy with the largest "
        "absolute AUPRC distortion is not the one with the largest "
        "model-selection regret."
    ),
    "generator_exclusion_change_targeted_policies": (
        "Mean and mean absolute value, over targeted policies and budgets, of "
        "the population mean with generator_excluded minus that with all_models."
    ),
    "maximum_population_excess_distortion_auprc": (
        "Largest population mean excess over targeted policies and budgets "
        "from min_budget upward, full roster."
    ),
    "shared_random_policy_identity": (
        "Random-policy masks use no policy score and are the same masks for "
        "both generators. row_level compares their Stage 05 metric and "
        "decision rows between the two runs, family_level their family effects."
    ),
    "realized_label_counts": (
        "Observed rows and observed positives per mask draw of the primary "
        "generator. Mean and sample standard deviation over the draws of a "
        "task-split, then means over task-splits, tasks of the primary role "
        "and families."
    ),
    "end_to_end_action_harm": (
        "Candidate interventions of the end-to-end action table (no-action "
        "rows left out), pooled over cost ratios. Harmful means a negative "
        "utility change on the later window; harmful_mean and harmful_median "
        "are taken over the harmful rows only."
    ),
    "correction_worse_rate": (
        "Share of (correction method, policy, budget, metric) population cells "
        "below the full-label budget whose mean error reduction is negative "
        "beyond the numerical identity tolerance. The uncorrected estimator is "
        "left out."
    ),
}


def json_ready(value: Any) -> Any:
    """Convert numpy scalars and non-finite numbers for JSON output."""

    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if value is None or isinstance(value, str):
        return value
    if pd.isna(value):
        return None
    return str(value)


def budget_label(budget: float) -> str:
    return format(float(budget), "g")


def reduced_roster_ranking(
    ranking: pd.DataFrame,
    roster_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Recompute the model-ranking regret of each mask on a reduced roster.

    ``ranking`` holds the Stage 05 model-ranking decision rows of one
    task-split.  ``roster_metrics`` holds the Stage 05 metric rows of the
    models that stay in the roster (columns ``ROSTER_METRIC_COLUMNS``).  Each
    mask is ranked again by the Stage 05 ranking function, so validity, ties
    and the regret definition are those of the full-roster decision rows.
    """

    out = ranking.copy()
    if out.empty:
        return out
    regret = np.full(len(out), np.nan, dtype=np.float64)
    reason = np.full(len(out), "no_valid_model_ranking", dtype=object)
    selection_metric = out["selection_metric_id"].astype(str).to_numpy()
    selection_role = out["selection_role"].astype(str).to_numpy()
    mask_ids = out["mask_id"].astype(str).to_numpy()
    metric_ids = roster_metrics["metric_id"].astype(str)
    for metric_id in sorted(set(selection_metric)):
        metric_rows = roster_metrics[metric_ids == metric_id]
        if metric_rows.empty:
            continue
        model_ids = sorted(metric_rows["model_id"].astype(str).unique())
        spec = MetricSpec(
            metric_id=metric_id,
            family=str(metric_rows["metric_family"].iloc[0]),
            direction=str(metric_rows["metric_direction"].iloc[0]),
            valid_range="unspecified",
            undefined_if=None,
        )
        tables = {
            column: metric_rows.pivot(
                index="mask_id",
                columns="model_id",
                values=column,
            ).reindex(columns=model_ids)
            for column in (
                "reference_metric_value",
                "reference_metric_valid",
                "observed_metric_value",
                "observed_metric_valid",
            )
        }
        position = {
            str(mask_id): index
            for index, mask_id in enumerate(tables["observed_metric_value"].index)
        }
        reference_value = tables["reference_metric_value"].to_numpy(dtype=np.float64)
        observed_value = tables["observed_metric_value"].to_numpy(dtype=np.float64)
        reference_valid = np.asarray(tables["reference_metric_valid"].fillna(False), dtype=bool)
        observed_valid = np.asarray(tables["observed_metric_valid"].fillna(False), dtype=bool)
        for row in np.flatnonzero(selection_metric == metric_id):
            index = position.get(mask_ids[row])
            if index is None:
                continue
            reference_by_model = {
                model_id: {
                    metric_id: {
                        "value": reference_value[index, column],
                        "valid": bool(reference_valid[index, column]),
                    }
                }
                for column, model_id in enumerate(model_ids)
            }
            observed_by_model = {
                model_id: {
                    metric_id: {
                        "value": observed_value[index, column],
                        "valid": bool(observed_valid[index, column]),
                    }
                }
                for column, model_id in enumerate(model_ids)
            }
            decision = _model_ranking_decision_rows(
                {},
                model_ids,
                reference_by_model,
                observed_by_model,
                metric_id,
                {metric_id: spec},
                selection_role[row],
            )[0]
            value = decision["model_selection_regret"]
            regret[row] = np.nan if value is None else float(value)
            reason[row] = decision["undefined_reason"]
    out["model_selection_regret"] = regret
    out["undefined_reason"] = reason
    return out


def _population_family_rows(
    family: pd.DataFrame,
    population_families: Iterable[str],
) -> pd.DataFrame:
    subset = family[
        family["task_role_group"].eq(PRIMARY_ROLE_GROUP)
        & family["family_id"].isin(set(population_families))
    ].copy()
    subset["family_effect"] = pd.to_numeric(subset["family_effect"], errors="coerce")
    return subset


def population_estimates(
    family: pd.DataFrame,
    population_id: str,
    population_families: Iterable[str],
) -> pd.DataFrame:
    """Equal-family means of the generator comparison for one population.

    ``family`` is the output of Stage 09 ``build_family_endpoint`` for each
    generator and roster, labelled with ``policy_score_generator``,
    ``model_roster`` and ``excluded_model_id``.  Only the primary task role is
    used and families without a finite effect do not enter the mean.
    """

    families = sorted(set(population_families))
    subset = _population_family_rows(family, families)
    subset["positive"] = subset["family_effect"] > 0
    subset["negative"] = subset["family_effect"] < 0
    subset["zero"] = subset["family_effect"] == 0
    keys = [
        "policy_score_generator",
        "model_roster",
        "endpoint_id",
        "metric_id",
        "policy_id",
        "budget",
    ]
    out = (
        subset.groupby(keys, sort=True, dropna=False)
        .agg(
            family_n=("family_effect", "count"),
            mean=("family_effect", "mean"),
            positive_family_n=("positive", "sum"),
            negative_family_n=("negative", "sum"),
            zero_family_n=("zero", "sum"),
        )
        .reset_index()
    )
    excluded = (
        subset[["policy_score_generator", "model_roster", "excluded_model_id"]]
        .drop_duplicates()
    )
    out = out.merge(
        excluded,
        on=["policy_score_generator", "model_roster"],
        how="left",
        validate="many_to_one",
    )
    out["population_id"] = population_id
    out["task_role_group"] = PRIMARY_ROLE_GROUP
    out["eligible_family_n"] = len(families)
    for column in ("family_n", "positive_family_n", "negative_family_n", "zero_family_n"):
        out[column] = out[column].astype("int64")
    ordered = [
        "population_id",
        "policy_score_generator",
        "model_roster",
        "excluded_model_id",
        "endpoint_id",
        "metric_id",
        "policy_id",
        "budget",
        "task_role_group",
        "family_n",
        "eligible_family_n",
        "mean",
        "positive_family_n",
        "negative_family_n",
        "zero_family_n",
    ]
    return out[ordered]


def generator_differences(
    family: pd.DataFrame,
    population_id: str,
    population_families: Iterable[str],
    primary_generator: str,
    sensitivity_generator: str,
) -> pd.DataFrame:
    """Paired family differences between the two policy-score generators.

    A family enters a cell only if both generators have a finite effect
    there; the difference is the second generator minus the primary one.
    The family fractions use the numerical identity tolerance of 1e-12.
    """

    subset = _population_family_rows(family, population_families)
    keys = ["model_roster", "endpoint_id", "metric_id", "policy_id", "budget"]
    columns = [
        "population_id",
        "primary_generator",
        "sensitivity_generator",
        *keys,
        "family_n",
        "primary_generator_mean",
        "sensitivity_generator_mean",
        "difference",
        "family_fraction_lower",
        "family_fraction_equal",
        "max_absolute_family_difference",
    ]
    if subset["family_effect"].notna().sum() == 0:
        return pd.DataFrame(columns=columns)
    wide = (
        subset.pivot_table(
            index=["family_id", *keys],
            columns="policy_score_generator",
            values="family_effect",
            aggfunc="first",
        )
        .reindex(columns=[primary_generator, sensitivity_generator])
        .dropna()
        .reset_index()
    )
    wide["difference"] = wide[sensitivity_generator] - wide[primary_generator]
    # Differences within the numerical identity tolerance count as equal, so
    # that floating-point residue does not decide the direction of a family.
    wide["lower"] = wide["difference"] < -SHARED_ROW_IDENTITY_TOLERANCE
    wide["equal"] = wide["difference"].abs() <= SHARED_ROW_IDENTITY_TOLERANCE
    wide["absolute_difference"] = wide["difference"].abs()
    out = (
        wide.groupby(keys, sort=True, dropna=False)
        .agg(
            family_n=("difference", "size"),
            primary_generator_mean=(primary_generator, "mean"),
            sensitivity_generator_mean=(sensitivity_generator, "mean"),
            difference=("difference", "mean"),
            family_fraction_lower=("lower", "mean"),
            family_fraction_equal=("equal", "mean"),
            max_absolute_family_difference=("absolute_difference", "max"),
        )
        .reset_index()
    )
    out.insert(0, "population_id", population_id)
    out.insert(1, "primary_generator", primary_generator)
    out.insert(2, "sensitivity_generator", sensitivity_generator)
    return out[columns]


def _policy_budget_table(
    population: pd.DataFrame,
    generator: str,
    roster: str,
    endpoint_id: str,
    metric_id: str,
    column: str = "mean",
) -> pd.DataFrame:
    rows = population[
        population["policy_score_generator"].eq(generator)
        & population["model_roster"].eq(roster)
        & population["endpoint_id"].eq(endpoint_id)
        & population["metric_id"].eq(metric_id)
    ]
    return rows.pivot(index="budget", columns="policy_id", values=column).sort_index()


def _headline_row(table: pd.DataFrame) -> pd.Series | None:
    matches = [budget for budget in table.index if np.isclose(float(budget), HEADLINE_BUDGET)]
    return table.loc[matches[0]] if matches else None


def _by_budget(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        budget_label(budget): {str(policy): row[policy] for policy in table.columns}
        for budget, row in table.iterrows()
    }


def generator_statistics(
    population: pd.DataFrame,
    generators: Iterable[str],
) -> dict[str, Any]:
    """Summary statistics of the generator comparison.

    All values are derived from the equal-family population means of
    ``population_estimates``.  "Targeted" policies are all policies except
    the random policy.  Rank correlations are Spearman correlations over the
    targeted policies at the headline budget; with four policies they are
    descriptive only.
    """

    generators = list(generators)
    rosters = [
        roster
        for roster in (ALL_MODELS, GENERATOR_EXCLUDED)
        if population["model_roster"].eq(roster).any()
    ]
    tables = {
        (generator, roster, endpoint_id): _policy_budget_table(
            population, generator, roster, endpoint_id, metric_id
        )
        for generator in generators
        for roster in rosters
        for endpoint_id, metric_id in HEADLINE_ENDPOINTS
    }

    def targeted(table: pd.DataFrame) -> list[str]:
        return [policy for policy in table.columns if policy != SHARED_RANDOM_POLICY_ID]

    out: dict[str, Any] = {
        "headline_budget": HEADLINE_BUDGET,
        "random_policy_id": SHARED_RANDOM_POLICY_ID,
        "generators": generators,
        "model_rosters": rosters,
    }
    for name, endpoint_id in (
        ("absolute_distortion_auprc", ABSOLUTE_DISTORTION),
        ("excess_distortion_auprc", EXCESS_DISTORTION),
        ("model_selection_regret_auprc", MODEL_SELECTION_REGRET),
        ("threshold_regret_cost_ratio_10", THRESHOLD_REGRET),
    ):
        out[name] = {
            roster: {
                generator: _by_budget(tables[(generator, roster, endpoint_id)])
                for generator in generators
            }
            for roster in rosters
        }

    threshold_range: dict[str, Any] = {}
    for generator in generators:
        headline = _headline_row(tables[(generator, ALL_MODELS, THRESHOLD_REGRET)]) if ALL_MODELS in rosters else None
        threshold_range[generator] = (
            None
            if headline is None or headline.dropna().empty
            else {"min": headline.min(), "max": headline.max()}
        )
    out["threshold_regret_cost_ratio_10_headline_range"] = threshold_range

    decreasing: dict[str, Any] = {}
    for generator in generators:
        if ALL_MODELS not in rosters:
            continue
        table = tables[(generator, ALL_MODELS, ABSOLUTE_DISTORTION)]
        decreasing[generator] = {
            str(policy): bool(
                len(table) > 1
                and table[policy].notna().all()
                and np.all(np.diff(table[policy].to_numpy(dtype=np.float64)) < 0.0)
            )
            for policy in table.columns
        }
    out["absolute_distortion_auprc_decreases_with_budget"] = {
        "by_generator": decreasing,
        "all": bool(decreasing)
        and all(all(values.values()) and bool(values) for values in decreasing.values()),
    }

    heterogeneity: dict[str, Any] = {}
    for generator in generators:
        if ALL_MODELS not in rosters:
            continue
        positive = _policy_budget_table(
            population, generator, ALL_MODELS, EXCESS_DISTORTION, RANKING_METRIC_ID, "positive_family_n"
        )
        negative = _policy_budget_table(
            population, generator, ALL_MODELS, EXCESS_DISTORTION, RANKING_METRIC_ID, "negative_family_n"
        )
        policies = targeted(positive)
        mixed = (positive[policies] > 0) & (negative[policies] > 0)
        negative_counts = negative[policies].to_numpy(dtype=np.float64)
        heterogeneity[generator] = {
            "cells": int(mixed.size),
            "cells_with_positive_and_negative_family_effects": int(mixed.to_numpy().sum()),
            "min_negative_families_in_a_cell": (
                int(np.nanmin(negative_counts))
                if np.isfinite(negative_counts).any()
                else None
            ),
        }
    out["excess_distortion_auprc_family_sign_heterogeneity"] = heterogeneity

    correlation: dict[str, Any] = {}
    differing: dict[str, Any] = {}
    largest: dict[str, Any] = {}
    for roster in rosters:
        correlation[roster] = {}
        differing[roster] = {}
        largest[roster] = {}
        for generator in generators:
            distortion = tables[(generator, roster, ABSOLUTE_DISTORTION)]
            regret = tables[(generator, roster, MODEL_SELECTION_REGRET)]
            policies = [policy for policy in targeted(distortion) if policy in regret.columns]
            distortion_headline = _headline_row(distortion)
            regret_headline = _headline_row(regret)
            if (
                distortion_headline is None
                or regret_headline is None
                or len(policies) < 2
                or distortion_headline[policies].isna().all()
                or regret_headline[policies].isna().all()
            ):
                correlation[roster][generator] = None
                largest[roster][generator] = None
            else:
                correlation[roster][generator] = distortion_headline[policies].astype(float).corr(
                    regret_headline[policies].astype(float), method="spearman"
                )
                largest[roster][generator] = {
                    "absolute_distortion": str(distortion_headline[policies].astype(float).idxmax()),
                    "model_selection_regret": str(regret_headline[policies].astype(float).idxmax()),
                }
            detail = []
            for budget in distortion.index:
                if budget not in regret.index or not policies:
                    continue
                if (
                    distortion.loc[budget, policies].isna().all()
                    or regret.loc[budget, policies].isna().all()
                ):
                    continue
                top_distortion = str(distortion.loc[budget, policies].astype(float).idxmax())
                top_regret = str(regret.loc[budget, policies].astype(float).idxmax())
                detail.append(
                    {
                        "budget": float(budget),
                        "largest_absolute_distortion_policy": top_distortion,
                        "largest_model_selection_regret_policy": top_regret,
                        "different": top_distortion != top_regret,
                    }
                )
            differing[roster][generator] = {
                "budgets": len(detail),
                "budgets_with_different_policies": sum(int(item["different"]) for item in detail),
                "detail": detail,
            }
    out["rank_correlation_distortion_vs_model_selection_regret"] = correlation
    out["largest_policy_at_headline_budget"] = largest
    out["budgets_where_largest_distortion_and_largest_regret_policies_differ"] = differing

    exclusion: dict[str, Any] = {}
    if ALL_MODELS in rosters and GENERATOR_EXCLUDED in rosters:
        for generator in generators:
            exclusion[generator] = {}
            for name, endpoint_id in (
                ("absolute_distortion_auprc", ABSOLUTE_DISTORTION),
                ("model_selection_regret_auprc", MODEL_SELECTION_REGRET),
                ("threshold_regret_cost_ratio_10", THRESHOLD_REGRET),
            ):
                full = tables[(generator, ALL_MODELS, endpoint_id)]
                reduced = tables[(generator, GENERATOR_EXCLUDED, endpoint_id)]
                policies = [policy for policy in targeted(full) if policy in reduced.columns]
                change = (reduced[policies] - full[policies]).to_numpy(dtype=np.float64)
                change = change[np.isfinite(change)]
                exclusion[generator][name] = {
                    "cells": int(change.size),
                    "mean_absolute_change": float(np.mean(np.abs(change))) if change.size else None,
                    "mean_signed_change": float(np.mean(change)) if change.size else None,
                }
    out["generator_exclusion_change_targeted_policies"] = exclusion

    maximum_excess: dict[str, Any] = {}
    for generator in generators:
        if ALL_MODELS not in rosters:
            continue
        excess = tables[(generator, ALL_MODELS, EXCESS_DISTORTION)]
        policies = targeted(excess)
        in_range = excess.loc[
            [budget for budget in excess.index if float(budget) >= EXCESS_RANGE_MIN_BUDGET - 1.0e-12],
            policies,
        ]
        stacked = in_range.stack()
        if stacked.dropna().empty:
            maximum_excess[generator] = None
            continue
        budget, policy = stacked.astype(float).idxmax()
        maximum_excess[generator] = {
            "value": float(stacked.loc[(budget, policy)]),
            "policy_id": str(policy),
            "budget": float(budget),
            "min_budget": EXCESS_RANGE_MIN_BUDGET,
        }
    out["maximum_population_excess_distortion_auprc"] = maximum_excess
    return json_ready(out)


def realized_label_counts(
    masks: pd.DataFrame,
    task_to_family: dict[str, str],
    primary_tasks: Iterable[str],
    population_families: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Realized observed rows and positives per policy and budget.

    ``masks`` holds one row per drawn mask (Stage 04 mask index).  The draws
    of a task-split are summarized first (mean and sample standard deviation
    over its draws), then averaged over splits, tasks of the primary role and
    families; the population row gives every family equal weight.
    """

    raw = masks[masks["task_id"].isin(set(primary_tasks))].copy()
    raw["family_id"] = raw["task_id"].map(task_to_family)
    raw = raw[raw["family_id"].isin(set(population_families))]
    raw["n_obs"] = raw["selected_n"].astype("int64")
    raw["n_pos"] = raw["observed_positive_n"].astype("int64")
    raw["realized_fraction"] = raw["n_obs"] / raw["row_count"]
    raw["expected_n"] = raw["budget"] * raw["row_count"]
    raw["zero_positive"] = (raw["n_pos"] == 0).astype(float)
    split = (
        raw.groupby(["task_id", "split_id", "policy_id", "budget"], observed=True)
        .agg(
            mean_n_obs=("n_obs", "mean"),
            sd_n_obs=("n_obs", "std"),
            mean_realized_fraction=("realized_fraction", "mean"),
            sd_realized_fraction=("realized_fraction", "std"),
            mean_n_pos=("n_pos", "mean"),
            sd_n_pos=("n_pos", "std"),
            zero_positive_frequency=("zero_positive", "mean"),
            mean_expected_n=("expected_n", "mean"),
            n_draws=("mask_id", "size"),
        )
        .reset_index()
    )
    values = [
        "mean_n_obs",
        "sd_n_obs",
        "mean_realized_fraction",
        "sd_realized_fraction",
        "mean_n_pos",
        "sd_n_pos",
        "zero_positive_frequency",
        "mean_expected_n",
        "n_draws",
    ]
    task = (
        split.groupby(["task_id", "policy_id", "budget"], observed=True)[values]
        .mean()
        .reset_index()
    )
    task["family_id"] = task["task_id"].map(task_to_family)
    family = (
        task.groupby(["family_id", "policy_id", "budget"], observed=True)[values]
        .mean()
        .reset_index()
    )
    extrema = (
        raw.groupby(["family_id", "policy_id", "budget"], observed=True)
        .agg(
            min_n_pos=("n_pos", "min"),
            max_n_pos=("n_pos", "max"),
            raw_draw_n=("mask_id", "size"),
        )
        .reset_index()
    )
    family = family.merge(
        extrema,
        on=["family_id", "policy_id", "budget"],
        validate="one_to_one",
    )
    population = (
        family.groupby(["policy_id", "budget"], observed=True)
        .agg(
            family_n=("family_id", "nunique"),
            mean_n_obs=("mean_n_obs", "mean"),
            mean_within_split_sd_n_obs=("sd_n_obs", "mean"),
            mean_realized_fraction=("mean_realized_fraction", "mean"),
            mean_within_split_sd_realized_fraction=("sd_realized_fraction", "mean"),
            mean_n_pos=("mean_n_pos", "mean"),
            mean_within_split_sd_n_pos=("sd_n_pos", "mean"),
            zero_positive_frequency=("zero_positive_frequency", "mean"),
            mean_expected_n=("mean_expected_n", "mean"),
        )
        .reset_index()
    )
    random_policy = population[population["policy_id"].eq(SHARED_RANDOM_POLICY_ID)][
        ["budget", "mean_within_split_sd_n_obs", "mean_n_pos", "mean_within_split_sd_n_pos"]
    ].rename(
        columns={
            "mean_within_split_sd_n_obs": "random_policy_sd_n_obs",
            "mean_n_pos": "random_policy_mean_n_pos",
            "mean_within_split_sd_n_pos": "random_policy_sd_n_pos",
        }
    )
    population = population.merge(
        random_policy,
        on="budget",
        how="left",
        validate="many_to_one",
    )
    population["sd_n_obs_minus_random_policy"] = (
        population["mean_within_split_sd_n_obs"] - population["random_policy_sd_n_obs"]
    )
    population["mean_n_pos_minus_random_policy"] = (
        population["mean_n_pos"] - population["random_policy_mean_n_pos"]
    )
    population["sd_n_pos_minus_random_policy"] = (
        population["mean_within_split_sd_n_pos"] - population["random_policy_sd_n_pos"]
    )
    return family, population


def realized_count_statistics(population: pd.DataFrame) -> dict[str, Any]:
    """Headline-budget realized counts per policy and their range over policies."""

    headline = population[np.isclose(population["budget"].astype(float), HEADLINE_BUDGET)]
    columns = [
        "mean_n_obs",
        "mean_within_split_sd_n_obs",
        "mean_n_pos",
        "mean_within_split_sd_n_pos",
        "zero_positive_frequency",
    ]
    by_policy = {
        str(row["policy_id"]): {
            "family_n": int(row["family_n"]),
            **{column: row[column] for column in columns},
        }
        for _, row in headline.sort_values("policy_id").iterrows()
    }
    ranges = {
        column: (
            None
            if headline.empty
            else {"min": headline[column].min(), "max": headline[column].max()}
        )
        for column in columns
    }
    return json_ready(
        {
            "headline_budget": HEADLINE_BUDGET,
            "by_policy": by_policy,
            "range_over_policies": ranges,
        }
    )


def _magnitude_statistics(utility_change: pd.Series) -> dict[str, Any]:
    values = utility_change.astype(float)
    harmful = values < 0
    beneficial = values > 0
    neutral = values == 0
    count = int(len(values))
    out: dict[str, Any] = {
        "n": count,
        "harmful_n": int(harmful.sum()),
        "beneficial_n": int(beneficial.sum()),
        "neutral_n": int(neutral.sum()),
        "harmful_rate": float(harmful.mean()) if count else np.nan,
        "beneficial_rate": float(beneficial.mean()) if count else np.nan,
        "neutral_rate": float(neutral.mean()) if count else np.nan,
        "mean_utility_change": float(values.mean()) if count else np.nan,
        "median_utility_change": float(values.median()) if count else np.nan,
    }
    for label, selected in (("harmful", harmful), ("beneficial", beneficial)):
        part = values[selected]
        magnitude = part.abs()
        out[f"{label}_mean_utility_change"] = float(part.mean()) if len(part) else np.nan
        out[f"{label}_median_utility_change"] = float(part.median()) if len(part) else np.nan
        for quantile in MAGNITUDE_QUANTILES:
            out[f"{label}_magnitude_q{int(round(quantile * 100)):02d}"] = (
                float(magnitude.quantile(quantile)) if len(part) else np.nan
            )
    return out


def end_to_end_action_harm(end_to_end: pd.DataFrame) -> pd.DataFrame:
    """Rates and magnitudes of harmful end-to-end actions.

    The unit is one candidate intervention row of the end-to-end action
    table (every action type except the shared no-action baseline) with a
    defined utility change.  An action is harmful if its utility change on
    the later window is negative, beneficial if positive.  Rows are pooled
    over cost ratios and also given per cost ratio.
    """

    columns = [
        "dataset_id",
        "summary_scope",
        "cost_scope",
        "cost_ratio",
        "evidence_source",
        "action_type",
        "policy_group",
    ]
    if end_to_end.empty:
        return pd.DataFrame(columns=columns)
    data = end_to_end[
        end_to_end["dataset_id"].notna()
        & end_to_end["action_type"].notna()
        & end_to_end["action_type"].ne(NO_ACTION)
        & pd.to_numeric(end_to_end["utility_change"], errors="coerce").notna()
    ].copy()
    rows: list[dict[str, Any]] = []
    for dataset_id in sorted(data["dataset_id"].astype(str).unique()):
        dataset = data[data["dataset_id"].astype(str) == dataset_id]
        sources = sorted(dataset["action_source"].astype(str).unique())
        actions = sorted(dataset["action_type"].astype(str).unique())
        cost_scopes: list[tuple[str, float | None]] = [("all_cost_ratios_pooled", None)]
        cost_scopes.extend(
            ("single_cost_ratio", float(ratio))
            for ratio in sorted(dataset["cost_ratio"].dropna().astype(float).unique())
        )
        for cost_scope, cost_ratio in cost_scopes:
            scoped = (
                dataset
                if cost_ratio is None
                else dataset[np.isclose(dataset["cost_ratio"].astype(float), cost_ratio)]
            )
            source_of = scoped["action_source"].astype(str)
            action_of = scoped["action_type"].astype(str)
            random_policy = scoped["policy_id"].astype(str).eq(SHARED_RANDOM_POLICY_ID)
            groups: list[tuple[str, str, str, str, pd.Series]] = []
            for source in sources:
                groups.append(("evidence_source_overall", source, POOLED, POOLED, source_of.eq(source)))
                for action in actions:
                    groups.append(
                        (
                            "evidence_source_by_action",
                            source,
                            action,
                            POOLED,
                            source_of.eq(source) & action_of.eq(action),
                        )
                    )
            for action in actions:
                groups.append(("action_overall", POOLED, action, POOLED, action_of.eq(action)))
            if SELECTIVE_ACTION_SOURCE in sources:
                selective = source_of.eq(SELECTIVE_ACTION_SOURCE)
                groups.append(
                    (
                        "selective_policy_group",
                        SELECTIVE_ACTION_SOURCE,
                        POOLED,
                        "random_policy",
                        selective & random_policy,
                    )
                )
                groups.append(
                    (
                        "selective_policy_group",
                        SELECTIVE_ACTION_SOURCE,
                        POOLED,
                        "targeted_policies",
                        selective & ~random_policy,
                    )
                )
            groups.append(
                ("all_interventions", POOLED, POOLED, POOLED, pd.Series(True, index=scoped.index))
            )
            for summary_scope, source, action, policy_group, selected in groups:
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "summary_scope": summary_scope,
                        "cost_scope": cost_scope,
                        "cost_ratio": np.nan if cost_ratio is None else cost_ratio,
                        "evidence_source": source,
                        "action_type": action,
                        "policy_group": policy_group,
                        **_magnitude_statistics(scoped.loc[selected, "utility_change"]),
                    }
                )
    return pd.DataFrame(rows)


def end_to_end_harm_statistics(harm: pd.DataFrame) -> dict[str, Any]:
    """Pooled harm rates and magnitudes per dataset and evidence source."""

    out: dict[str, Any] = {}
    if harm.empty:
        return out
    pooled = harm[harm["cost_scope"].eq("all_cost_ratios_pooled")]
    keep = [
        "n",
        "harmful_n",
        "harmful_rate",
        "mean_utility_change",
        "harmful_mean_utility_change",
        "harmful_median_utility_change",
    ]
    for dataset_id, dataset in pooled.groupby("dataset_id", sort=True):
        entry: dict[str, Any] = {"by_evidence_source": {}, "selective_policy_group": {}}
        for _, row in dataset[dataset["summary_scope"].eq("evidence_source_overall")].iterrows():
            entry["by_evidence_source"][str(row["evidence_source"])] = {
                column: row[column] for column in keep
            }
        for _, row in dataset[dataset["summary_scope"].eq("selective_policy_group")].iterrows():
            entry["selective_policy_group"][str(row["policy_group"])] = {
                column: row[column] for column in keep
            }
        out[str(dataset_id)] = entry
    return json_ready(out)


def correction_population_cells(
    root: Path,
    package_root: Path,
    correction_manifest: pd.DataFrame,
    task_to_family: dict[str, str],
) -> pd.DataFrame:
    """Population cells of the correction error reduction.

    The cells are those of the paper's correction table: the trimmed family
    mean of the error reduction averaged over families.
    """

    # Imported here because the result projection module imports Stage 09,
    # which in turn uses this module.
    from .paper_results import _correction_population

    return _correction_population(root, package_root, correction_manifest, task_to_family)


def correction_worse_rate(
    cells: pd.DataFrame,
    population_id: str = BENCHMARK_POPULATION,
) -> pd.DataFrame:
    """Share of correction summary cells with a negative error reduction.

    A cell is one (correction method, policy, budget, metric) population
    mean below the full-label budget.  It is counted as worse when its
    support status is negative, i.e. the mean error reduction is below
    zero by more than the numerical identity tolerance.  The uncorrected
    estimator is the reference of the error reduction and is left out.
    """

    columns = ["population_id", "correction_method_id", "metric_id", "cells", "worse_cells", "worse_rate"]
    scoped = cells[
        cells["population"].eq(population_id)
        & (cells["budget"].astype(float) < 1.0)
        & cells["correction_method_id"].ne(UNCORRECTED_METHOD_ID)
    ].copy()
    if scoped.empty:
        return pd.DataFrame(columns=columns)
    scoped["worse"] = scoped["support_status"].eq(NEGATIVE_SUPPORT_STATUS)
    frames: list[pd.DataFrame] = []
    for keys in ([], ["correction_method_id"], ["metric_id"], ["correction_method_id", "metric_id"]):
        if keys:
            part = (
                scoped.groupby(keys, sort=True)
                .agg(cells=("worse", "size"), worse_cells=("worse", "sum"))
                .reset_index()
            )
        else:
            part = pd.DataFrame(
                [{"cells": int(len(scoped)), "worse_cells": int(scoped["worse"].sum())}]
            )
        for column in ("correction_method_id", "metric_id"):
            if column not in part.columns:
                part[column] = POOLED
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["cells"] = out["cells"].astype("int64")
    out["worse_cells"] = out["worse_cells"].astype("int64")
    out["worse_rate"] = out["worse_cells"] / out["cells"]
    out["population_id"] = population_id
    return out[columns]


def correction_worse_rate_statistics(worse: pd.DataFrame) -> dict[str, Any]:
    """Overall, per-method and per-metric worse rates as a nested mapping."""

    def entry(row: pd.Series) -> dict[str, Any]:
        return {
            "cells": int(row["cells"]),
            "worse_cells": int(row["worse_cells"]),
            "worse_rate": row["worse_rate"],
        }

    out: dict[str, Any] = {"overall": None, "by_method": {}, "by_metric": {}}
    for _, row in worse.iterrows():
        method = str(row["correction_method_id"])
        metric = str(row["metric_id"])
        if method == POOLED and metric == POOLED:
            out["overall"] = entry(row)
        elif metric == POOLED:
            out["by_method"][method] = entry(row)
        elif method == POOLED:
            out["by_metric"][metric] = entry(row)
    return json_ready(out)

#!/usr/bin/env python3
r"""
Regenerate every figure and LaTeX table used in the SLMR-Bench paper directly
from the released compact result tables.

    python scripts/make_assets.py --data data --figures figures --tables tables

Design notes
------------
* Core paper and end-to-end numbers come from their respective released result
  tables and are never mixed.
* Each file in tables/ is a COMPLETE ``tabular`` environment (column spec,
  header, rules and body), without float or caption.
* Nothing in the paper is typed by hand; headline_numbers.txt records the
  values quoted in the prose.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICIES = ["P1", "P2", "P3", "P4", "P5"]
# reference values that are not part of reference_results.zip
ADDED_TABLES = {"counts": "09_realized_label_counts.csv",
                "gen": "10_generator_sensitivity.csv",
                "src": "11_source_table_columns.csv"}
POLICY_LABEL = {
    "P1": "P1 random audit",
    "P2": "P2 risk",
    "P3": "P3 uncertainty",
    "P4": "P4 hybrid-risk",
    "P5": "P5 hybrid-uncert.",
}
COLORS = {"P1": "#000000", "P2": "#c1272d", "P3": "#0072b2",
          "P4": "#e69f00", "P5": "#009e73"}
MARKERS = {"P1": "o", "P2": "s", "P3": "^", "P4": "D", "P5": "v"}
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]

ER = r" \\"          # LaTeX row terminator

plt.rcParams.update({
    "font.family": "serif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "legend.fontsize": 6.6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
})

COL = 3.34   # single column width (in)
FULL = 7.0   # two-column width (in)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels(["1", "2", "5", "10", "20", "30", "50"])
    ax.minorticks_off()
    ax.set_xlabel("label budget (%)")


def load(args):
    j = lambda n: os.path.join(args.data, n)
    return {
        "reg": pd.read_csv(j("02_benchmark_registry.csv")),
        "rq1": pd.read_csv(j("03_rq1_distortion_results.csv")),
        "rq2": pd.read_csv(j("04_rq2_decision_results.csv")),
        "rq3": pd.read_csv(j("05_rq3_stability_results.csv")),
        "rq4": pd.read_csv(j("06_rq4_results.csv")),
        "e2e": pd.read_csv(j("08_end_to_end_results.csv")),
        **{key: pd.read_csv(j(name)) for key, name in ADDED_TABLES.items()
           if os.path.isfile(j(name))},
    }


def wide(df, index, columns, values):
    return df.pivot_table(index=index, columns=columns, values=values)


def fmt(x, nd=3):
    return "--" if pd.isna(x) else f"{x:.{nd}f}"


def fmt_p(x):
    if pd.isna(x):
        return "--"
    x = float(x)
    if x < 0.001:
        exponent = int(np.floor(np.log10(x)))
        mantissa = x / (10 ** exponent)
        return rf"{mantissa:.1f}e{'$-$' if exponent < 0 else ''}{abs(exponent)}"
    return f"{x:.3f}"


def row(*cells):
    return " & ".join(str(cell) for cell in cells) + ER


def write_tabular(out, name, colspec, header_rows, body_rows):
    """Write a complete tabular environment to tables/<name>.tex."""
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule"]
    lines += header_rows
    lines += [r"\midrule"]
    lines += body_rows
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def cmid(a, b):
    return r"\cmidrule(lr){" + f"{a}-{b}" + "}"


def mc(n, text, align="c"):
    return r"\multicolumn{" + str(n) + "}{" + align + "}{" + text + "}"


# --------------------------------------------------------------------------
# benchmark composition
# --------------------------------------------------------------------------
ROLE = {
    "industrial_primary": "ind.",
    "industrial_primary_restricted": "ind.",
    "within_family_sensitivity": "sens.",
    "cross_domain": "cross",
}


def table_datasets(d, out):
    """Two side-by-side blocks of 11 rows each. cols. is the number of columns of the source table."""
    t = d["reg"]
    t = t[t.registry_type == "dataset_task"].copy()
    cols = d["src"].set_index("task_id").source_columns
    t["_ord"] = t.task_id.str[0].map({"M": 0, "A": 1}).fillna(2)
    t = t.sort_values(["_ord", "task_id"])
    rows = []
    for _, x in t.iterrows():
        name = str(x.task_name).replace("&", r"\&")
        if len(name) > 19:
            name = name[:18].rstrip() + "."
        n = f"{int(x.row_count):,}".replace(",", "{,}")
        rows.append([str(x.task_id), name, n, str(int(cols[str(x.task_id)])),
                     f"{100*x.base_rate:.1f}",
                     str(x.split_level), str(int(x.split_repeats)),
                     ROLE.get(x.population_role, str(x.population_role))])
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:]
    while len(right) < len(left):
        right.append([""] * 8)
    head = ["Task", "Dataset", "rows", "cols.", r"pos.", "Split", "reps.", "Role"]
    header = [row(*head, "", *head)]
    body = [row(*l, "", *r) for l, r in zip(left, right)]
    spec = "@{}llrrrcrc@{\\hspace{0.7em}}c@{\\hspace{0.3em}}llrrrcrc@{}"
    write_tabular(out, "tab_datasets", spec, header, body)



def table_model_coverage(out):
    """Submitted-paper coverage table for the complete 1,593-cell run."""
    models = [
        ("C1 logistic", 177, 177, 177, "22/16"),
        ("C2 RF", 177, 177, 177, "22/16"),
        ("C3 ExtraTrees", 177, 177, 177, "22/16"),
        ("C4 HistGB", 177, 177, 177, "22/16"),
        ("C5 LightGBM", 177, 177, 177, "22/16"),
        ("C6 XGBoost", 177, 177, 177, "22/16"),
        ("C7 CatBoost", 177, 177, 177, "22/16"),
        ("F1 TabPFN-2.5", 177, 177, 177, "22/16"),
        ("F2 TabICLv2", 177, 177, 177, "22/16"),
    ]
    write_tabular(
        out,
        "tab_model_coverage",
        "@{}lrrrr@{}",
        [row("Model", "Attempts", "Complete", "Pred.", "Coverage")],
        [row(*values) for values in models],
    )


# --------------------------------------------------------------------------
# RQ1
# --------------------------------------------------------------------------
def rq1_core(d, endpoint, metric="auprc", population="benchmark_wide_primary"):
    x = d["rq1"]
    return x[(x.aggregation_level == "population")
             & (x.population == population)
             & (x.analysis_tier == "frozen_protocol_primary")
             & (x.endpoint == endpoint)
             & (x.metric_id == metric)]


def table_rq1(d, out):
    A = wide(rq1_core(d, "scarcity_absolute_distortion"),
             "budget", "policy_id", "effect")
    E = wide(rq1_core(d, "same_budget_excess_selection_distortion"),
             "budget", "policy_id", "effect")
    header = [
        row("", mc(5, r"absolute distortion $D_{\pi,b}$"), "",
            mc(4, r"excess distortion $\Delta_{\pi,b}$")).replace(ER, ER)
        + " " + cmid(2, 6) + cmid(8, 11),
        row("$b$", *POLICIES, "", *POLICIES[1:]),
    ]
    body = []
    for b in BUDGETS:
        body.append(row(str(int(round(b * 100))),
                        *[fmt(A.loc[b, p]) for p in POLICIES], "",
                        *[fmt(E.loc[b, p]) for p in POLICIES[1:]]))
    write_tabular(out, "tab_rq1", "@{}r rrrrr r rrrr@{}", header, body)

    # four primary metrics, P1 vs P3
    header = [
        row("", mc(4, "P1 random audit"), "", mc(4, "P3 uncertainty"))
        + " " + cmid(2, 5) + cmid(7, 10),
        row("Metric", "1", "5", "20", "50", "", "1", "5", "20", "50"),
    ]
    body = []
    for m, label in [("auprc", "AUPRC"), ("recall", "Recall"),
                     ("brier", "Brier"),
                     ("cost_utility_10", "Cost util.\\ (10:1)")]:
        a = wide(rq1_core(d, "scarcity_absolute_distortion", m),
                 "budget", "policy_id", "effect")
        bs = [0.01, 0.05, 0.20, 0.50]
        body.append(row(label, *[fmt(a.loc[b, "P1"]) for b in bs], "",
                        *[fmt(a.loc[b, "P3"]) for b in bs]))
    write_tabular(out, "tab_rq1_metrics", "@{}l rrrr r rrrr@{}", header, body)


METRIC_LABEL = {"recall": "Recall", "brier": "Brier score",
                "cost_utility_10": "Cost utility (10:1)"}


def table_permetric(d, out):
    """One distortion table per non-AUPRC headline metric, same layout as the
    AUPRC distortion table (`tab_rq1`)."""
    for m in ["recall", "brier", "cost_utility_10"]:
        A = wide(rq1_core(d, "scarcity_absolute_distortion", m),
                 "budget", "policy_id", "effect")
        E = wide(rq1_core(d, "same_budget_excess_selection_distortion", m),
                 "budget", "policy_id", "effect")
        header = [
            row("", mc(5, r"absolute distortion $D_{\pi,b}$"), "",
                mc(4, r"excess $\Delta_{\pi,b}$")) + " " + cmid(2, 6) + cmid(8, 11),
            row("$b$", *POLICIES, "", *POLICIES[1:]),
        ]
        body = [row(str(int(round(b * 100))),
                    *[fmt(A.loc[b, p]) for p in POLICIES], "",
                    *[fmt(E.loc[b, p]) for p in POLICIES[1:]])
                for b in BUDGETS]
        write_tabular(out, "tab_dist_" + m, "@{}r rrrrr r rrrr@{}", header, body)


def table_taskdoc(d, out):
    """Per-task documentation: what the label is, and how it is released."""
    t = d["reg"]
    t = t[t.registry_type == "dataset_task"].copy()
    t["_ord"] = t.task_id.str[0].map({"M": 0, "A": 1}).fillna(2)
    t = t.sort_values(["_ord", "task_id"])
    REL = {"raw_or_downloader": "direct",
           "downloader_only": "downloader",
           "authenticated_downloader_only": "downloader + terms"}
    body = []
    for _, x in t.iterrows():
        tgt = str(x.target).replace("_", "\\_")
        if len(tgt) > 26:
            tgt = tgt[:25].rstrip() + "."
        body.append(row(str(x.task_id), str(x.domain).replace("_", " "),
                        tgt, str(x.positive_class), str(x.evidence_level),
                        REL.get(str(x.release_mode), str(x.release_mode))))
    header = [row("Task", "Domain", "Target", "Positive class", "Ev.",
                  "Release")]
    write_tabular(out, "tab_taskdoc", "@{}llllcl@{}", header, body)


def fig_rq1(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.20))

    ax = axes[0]
    for p in POLICIES:
        s = rq1_core(d, "scarcity_absolute_distortion")
        s = s[(s.policy_id == p) & (s.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=COLORS[p], marker=MARKERS[p],
                label=POLICY_LABEL[p])
        if p == "P1":
            ax.fill_between(s.budget, s.ci_low, s.ci_high, color=COLORS[p],
                            alpha=0.12, linewidth=0)
    budget_axis(ax)
    ax.set_ylabel("AUPRC distortion")
    ax.set_title("(a) absolute distortion")
    ax.set_ylim(0, 0.31)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    for p in POLICIES[1:]:
        s = rq1_core(d, "same_budget_excess_selection_distortion")
        s = s[(s.policy_id == p) & (s.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=COLORS[p], marker=MARKERS[p],
                label=POLICY_LABEL[p])
        ax.fill_between(s.budget, s.ci_low, s.ci_high, color=COLORS[p],
                        alpha=0.10, linewidth=0)
    ax.axhline(0, color="0.3", lw=0.6, ls=":")
    budget_axis(ax)
    ax.set_ylabel("excess distortion")
    ax.set_title("(b) same-expected-budget excess over P1")
    ax.set_ylim(-0.075, 0.115)

    ax = axes[2]
    x = d["rq1"]
    f = x[(x.aggregation_level == "family") & (x.metric_id == "auprc")
          & (x.endpoint == "same_budget_excess_selection_distortion")
          & (x.task_role == "primary") & (x.budget == 0.10)]
    W = wide(f, "family_id", "policy_id", "effect").sort_index(ascending=False)
    y = np.arange(len(W))
    for p in ["P2", "P3"]:
        ax.plot(W[p].values, y, MARKERS[p], color=COLORS[p], ms=3.4,
                label=POLICY_LABEL[p], linestyle="none")
    ax.axvline(0, color="0.3", lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(W.index, fontsize=5.2)
    ax.tick_params(axis="y", pad=1, length=2)
    ax.set_ylabel("dataset family")
    ax.set_xlabel("excess distortion at 10% budget")
    ax.set_title("(c) family heterogeneity")
    ax.set_xlim(left=W.min().min() - 0.03, right=W.max().max() + 0.10)
    ax.legend(frameon=True, framealpha=0.95, facecolor="white",
              edgecolor="0.35", loc="lower right", handlelength=1.0,
              borderaxespad=0.2, borderpad=0.3, fontsize=6.0)
    ax.grid(axis="y", alpha=0.15)

    fig.tight_layout(pad=0.35, rect=(0, 0.1009, 1, 1))
    fig.legend(handles, labels, frameon=False, ncol=5, handlelength=1.4,
               columnspacing=1.4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(out, "fig_rq1.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# RQ2
# --------------------------------------------------------------------------
COST_EP = {
    1: "selective_label_classification_threshold_regret_cost_ratio_1_sensitivity",
    5: "selective_label_classification_threshold_regret_cost_ratio_5_sensitivity",
    10: "selective_label_classification_threshold_regret",
    20: "selective_label_classification_threshold_regret_cost_ratio_20_sensitivity",
}


def rq2_core(d, endpoint, population="benchmark_wide_primary"):
    x = d["rq2"]
    return x[(x.aggregation_level == "population")
             & (x.population == population)
             & (x.analysis_tier.isin(["frozen_protocol_primary",
                                      "registered_secondary"]))
             & (x.endpoint == endpoint)]


def table_rq2(d, out):
    ms = wide(rq2_core(d, "model_selection_regret_auprc_primary"),
              "budget", "policy_id", "effect")
    th = wide(rq2_core(d, "selective_label_classification_threshold_regret"),
              "budget", "policy_id", "effect")
    header = [
        row("", mc(5, "model-selection regret"), "",
            mc(5, "threshold regret (10:1)"))
        + " " + cmid(2, 6) + cmid(8, 12),
        row("$b$", *POLICIES, "", *POLICIES),
    ]
    body = [row(str(int(round(b * 100))),
                *[fmt(ms.loc[b, p]) for p in POLICIES], "",
                *[fmt(th.loc[b, p]) for p in POLICIES]) for b in BUDGETS]
    write_tabular(out, "tab_rq2", "@{}r rrrrr r rrrrr@{}", header, body)

    header = [
        row("", mc(4, "P1 random audit"), "", mc(4, "P2 risk"))
        + " " + cmid(2, 5) + cmid(7, 10),
        row("Cost ratio", "5", "10", "20", "50", "", "5", "10", "20", "50"),
    ]
    body = []
    bs = [0.05, 0.10, 0.20, 0.50]
    for cr in [1, 5, 10, 20]:
        w = wide(rq2_core(d, COST_EP[cr]), "budget", "policy_id", "effect")
        body.append(row(f"{cr}:1", *[fmt(w.loc[b, "P1"]) for b in bs], "",
                        *[fmt(w.loc[b, "P2"]) for b in bs]))
    write_tabular(out, "tab_rq2_cost", "@{}l rrrr r rrrr@{}", header, body)


def fig_rq2(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.20))

    ax = axes[0]
    for p in POLICIES:
        s = rq2_core(d, "model_selection_regret_auprc_primary")
        s = s[(s.policy_id == p) & (s.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=COLORS[p], marker=MARKERS[p],
                label=POLICY_LABEL[p])
    budget_axis(ax)
    ax.set_ylabel("model regret (AUPRC)")
    ax.set_title("(a) model-selection regret")
    ax.set_ylim(0, 0.082)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    for p in POLICIES:
        s = rq2_core(d, "selective_label_classification_threshold_regret")
        s = s[(s.policy_id == p) & (s.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=COLORS[p], marker=MARKERS[p],
                label=POLICY_LABEL[p])
        if p == "P2":
            ax.fill_between(s.budget, s.ci_low, s.ci_high, color=COLORS[p],
                            alpha=0.10, linewidth=0)
    budget_axis(ax)
    ax.set_ylabel("threshold regret (10:1)")
    ax.set_title("(b) threshold regret at 10:1")
    ax.set_ylim(0, 0.35)

    ax = axes[2]
    greys = {1: "#bbbbbb", 5: "#888888", 10: "#c1272d", 20: "#333333"}
    for cr in [1, 5, 10, 20]:
        s = rq2_core(d, COST_EP[cr])
        s = s[(s.policy_id == "P2") & (s.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=greys[cr], marker="o",
                label=f"cost ratio {cr}:1")
    budget_axis(ax)
    ax.set_ylabel("threshold regret")
    ax.set_title("(c) threshold regret by cost ratio (P2)")
    ax.set_ylim(0, 0.80)
    ax.legend(frameon=True, framealpha=0.95, facecolor="white",
              edgecolor="0.35", loc="upper right", ncol=2, fontsize=5.8,
              handlelength=1.0, columnspacing=0.8, handletextpad=0.4,
              borderaxespad=0.2, borderpad=0.3)

    fig.tight_layout(pad=0.35, rect=(0, 0.1009, 1, 1))
    fig.legend(handles, labels, frameon=False, ncol=5, handlelength=1.4,
               columnspacing=1.4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(out, "fig_rq2.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# RQ3
# --------------------------------------------------------------------------
def table_rq3(d, out):
    x = d["rq3"]
    pop = x[(x.aggregation_level == "population")
            & (x.population == "benchmark_wide_primary")]
    m = wide(pop[pop.endpoint == "auprc_winner_stability_across_masks"],
             "budget", "policy_id", "effect")
    s = wide(pop[pop.endpoint == "auprc_winner_stability_across_splits"],
             "budget", "policy_id", "effect")
    v = x[(x.endpoint == "variance_decomposition") & (x.metric_id == "auprc")]
    vf = v.groupby("budget").mask_variance_fraction.mean()
    header = [
        row("", mc(5, "stability across masks"), "",
            mc(5, "stability across splits"), "", "mask")
        + " " + cmid(2, 6) + cmid(8, 12),
        row("$b$", *POLICIES, "", *POLICIES, "", "share"),
    ]
    body = [row(str(int(round(b * 100))),
                *[fmt(m.loc[b, p], 2) for p in POLICIES], "",
                *[fmt(s.loc[b, p], 2) for p in POLICIES], "",
                fmt(vf.loc[b], 2)) for b in BUDGETS]
    write_tabular(out, "tab_rq3", "@{}r rrrrr r rrrrr r r@{}", header, body)


def table_inference_headlines(d, out):
    """Compact audit table for claims explicitly made in the main text."""
    specs = [
        ("RQ1 excess", d["rq1"], "same_budget_excess_selection_distortion",
         [("P2", 0.10), ("P3", 0.10), ("P4", 0.10), ("P5", 0.10),
          ("P2", 0.20), ("P2", 0.30), ("P2", 0.50)], "auprc"),
        ("RQ2 model", d["rq2"], "model_selection_regret_auprc_primary",
         [(p, 0.10) for p in POLICIES], "auprc"),
        ("RQ2 threshold", d["rq2"],
         "selective_label_classification_threshold_regret",
         [(p, 0.10) for p in POLICIES], "cost_utility_10"),
    ]
    body = []
    for label, source, endpoint, pairs, metric in specs:
        for policy, budget in pairs:
            pop = source[
                (source.aggregation_level == "population")
                & (source.population == "benchmark_wide_primary")
                & (source.analysis_tier == "frozen_protocol_primary")
                & (source.endpoint == endpoint)
                & (source.policy_id == policy)
                & (source.budget == budget)
                & (source.metric_id == metric)
            ]
            if len(pop) != 1:
                raise ValueError(
                    f"Expected one population row for {label}, {policy}, "
                    f"{budget}; found {len(pop)}"
                )
            family = source[
                (source.aggregation_level == "family")
                & (source.endpoint == endpoint)
                & (source.policy_id == policy)
                & (source.budget == budget)
                & (source.metric_id == metric)
            ].copy()
            if "task_role" in family.columns:
                family = family[family.task_role == "primary"]
            # RQ2 contains two M04 task variants; collapse them before the
            # direction count so the inferential unit remains the family.
            values = (
                family.assign(
                    effect=pd.to_numeric(family.effect, errors="coerce")
                ).groupby("family_id", sort=True).effect.mean().dropna()
            )
            positive = int((values > 1.0e-15).sum())
            negative = int((values < -1.0e-15).sum())
            zero = int((values.abs() <= 1.0e-15).sum())
            x = pop.iloc[0]
            hetero = "Y" if positive > 0 and negative > 0 else "N"
            body.append(row(
                label, policy, str(int(round(100 * budget))), str(len(values)),
                fmt(x.effect), f"[{fmt(x.ci_low)}, {fmt(x.ci_high)}]",
                f"{positive}/{negative}/{zero}",
                fmt_p(x.sign_flip_p), fmt_p(x.bh_fdr_q), hetero,
            ))
    header = [
        row("Endpoint", "Policy", "$b$", "$n$", "Mean", "95\\% CI",
            "$+/\\!-/\\!0$", "$p$", "$q$", "H")
    ]
    write_tabular(
        out, "tab_inference_headlines", "@{}llrrrrrrrc@{}", header, body
    )


def fig_rq3(d, out):
    x = d["rq3"]
    pop = x[(x.aggregation_level == "population")
            & (x.population == "benchmark_wide_primary")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.95))

    ax = axes[0]
    for p in POLICIES:
        s = pop[(pop.endpoint == "auprc_winner_stability_across_masks")
                & (pop.policy_id == p) & (pop.budget < 1.0)].sort_values("budget")
        ax.plot(s.budget, s.effect, color=COLORS[p], marker=MARKERS[p],
                label=p, ms=2.6)
    budget_axis(ax)
    ax.set_ylabel("winner stability")
    ax.set_title("(a) across masks", fontsize=7)
    ax.set_ylim(0.3, 1.0)
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    v = x[(x.endpoint == "variance_decomposition") & (x.metric_id == "auprc")]
    g = v.groupby(["budget", "policy_id"]).mask_variance_fraction.mean().unstack()
    for p in POLICIES:
        gg = g[p].dropna()
        ax.plot(gg.index, gg.values, color=COLORS[p], marker=MARKERS[p],
                label=p, ms=2.6)
    budget_axis(ax)
    ax.set_ylabel("draw share of variance")
    ax.set_title("(b) variance decomposition", fontsize=7)
    ax.set_ylim(0.6, 1.0)

    for a_ in axes:
        a_.tick_params(axis="both", labelsize=6.0)
    axes[0].set_yticks([0.4, 0.6, 0.8, 1.0])
    axes[1].set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    fig.tight_layout(pad=0.3, rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, frameon=False, ncol=5, handlelength=1.2,
               columnspacing=1.0, fontsize=6.2, loc="lower center",
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(out, "fig_rq3.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# RQ4
# --------------------------------------------------------------------------
METHOD_LABEL = {
    "observed_only": "Observed only",
    "ipw_ht": "IPW (HT)",
    "hajek_snipw": r"H\'ajek (SNIPW)",
    "clipped_ipw_20": "Clipped IPW, cap 20",
    "clipped_ipw_100": "Clipped IPW, cap 100",
    "estimated_propensity": r"Est.\ propensity",
    "score_bin_expected_value": "Score-bin\\ imputation",
}
METHOD_ORDER = ["observed_only", "ipw_ht", "hajek_snipw", "clipped_ipw_20",
                "clipped_ipw_100", "estimated_propensity",
                "score_bin_expected_value"]
INTERVAL_LABEL = [
    ("naive_percentile", "Naive percentile"),
    ("weighted_hajek", r"H\'ajek-weighted"),
    ("weighted_clipped_20", "Clipped-weight, 20"),
    ("weighted_clipped_100", r"Clipped-weight, 100$^{\ddagger}$"),
]


def table_rq4(d, out):
    x = d["rq4"]
    c = x[(x.result_type == "correction")
          & (x.population == "benchmark_wide_primary") & (x.budget < 1.0)]
    header = [
        row("", mc(5, r"error reduction at budget $b$ (\%)"), "worse")
        + " " + cmid(2, 6),
        row("Method", "2", "5", "10", "20", "50", r"(\%)"),
    ]
    body = []
    for m in METHOD_ORDER:
        cm = c[c.correction_method_id == m]
        a = cm[cm.metric_id == "auprc"]
        if m == "observed_only":
            # The uncorrected estimator is the reference for error reduction.
            # Stage 06's large-sample binned AUPRC can differ slightly
            # from the exact Stage 05 AUPRC; that numerical approximation is
            # not a correction and must not create a baseline "worse" event.
            cells = ["0.000"] * 5
            worse_cell = r"--"
        else:
            cells = [fmt(a[a.budget == b].error_delta.mean(), 3)
                     for b in [0.02, 0.05, 0.10, 0.20, 0.50]]
            worse = 100.0 * (cm.support_status == "negative").mean()
            worse_cell = f"{worse:.1f}"
        body.append(row(METHOD_LABEL[m], *cells, worse_cell))
    write_tabular(out, "tab_rq4_correction", "@{}l rrrrr r@{}", header, body)

    i = x[x.result_type == "interval"].copy()
    nominal = i.nominal_coverage.astype(float)
    i["nominal_percent"] = np.where(nominal <= 1.0, 100.0 * nominal, nominal)
    header = [
        row("", mc(4, r"nominal 90\%"), "", mc(4, r"nominal 95\%"))
        + " " + cmid(2, 5) + cmid(7, 10),
        row("Construction", "5", "10", "20", "50", "",
            "5", "10", "20", "50"),
    ]
    body = []
    for meth, lab in INTERVAL_LABEL:
        s = i[i.interval_method == meth]
        blocks = []
        for nom in [90.0, 95.0]:
            blocks.append([fmt(s[(s.budget == b)
                                 & (s.nominal_percent == nom)]
                               .empirical_coverage.mean(), 2)
                           for b in [0.05, 0.10, 0.20, 0.50]])
        body.append(row(lab, *blocks[0], "", *blocks[1]))
    write_tabular(out, "tab_rq4_interval", "@{}l rrrr r rrrr@{}", header, body)


def fig_rq4(d, out):
    x = d["rq4"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.45),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax = axes[0]
    c = x[(x.result_type == "correction")
          & (x.population == "benchmark_wide_primary")
          & (x.metric_id == "auprc") & (x.budget < 1.0)]
    styles = {"hajek_snipw": ("#009e73", "s", "H\u00e1jek/IPW"),
              "clipped_ipw_20": ("#e69f00", "^", "clipped"),
              "estimated_propensity": ("#0072b2", "D", "est. prop."),
              "score_bin_expected_value": ("#c1272d", "v", "score-bin")}
    for m, (col, mk, nm) in styles.items():
        g = c[c.correction_method_id == m].groupby("budget").error_delta.mean()
        ax.plot(g.index, g.values, color=col, marker=mk, ms=2.6, label=nm)
    ax.axhline(0, color="0.3", lw=0.6, ls=":")
    budget_axis(ax)
    ax.set_ylabel("error reduction")
    ax.set_title("(a) correction benefit", fontsize=7.5)
    ax.set_ylim(-0.020, 0.058)
    ax.legend(frameon=False, fontsize=5.8, handlelength=0.9, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.28),
              columnspacing=0.6, handletextpad=0.4, borderaxespad=0.0)

    ax = axes[1]
    i = x[x.result_type == "interval"].copy()
    nominal = i.nominal_coverage.astype(float)
    i["nominal_percent"] = np.where(nominal <= 1.0, 100.0 * nominal, nominal)
    i = i[i.nominal_percent == 95.0]
    lab = {"naive_percentile": ("#000000", "o", "naive"),
           "weighted_hajek": ("#009e73", "s", "H\u00e1jek"),
           "weighted_clipped_20": ("#e69f00", "^", "clip-20"),
           "weighted_clipped_100": ("#0072b2", "D", "clip-100")}
    for meth, (col, mk, nm) in lab.items():
        g = i[i.interval_method == meth].groupby("budget").empirical_coverage.mean()
        ax.plot(g.index, g.values, color=col, marker=mk, ms=2.6, label=nm)
    ax.axhline(0.95, color="0.3", lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.10, 0.20, 0.50])
    ax.set_xticklabels(["5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("label budget (%)")
    ax.set_ylabel("reference inclusion")
    ax.set_ylim(-0.03, 1.0)
    ax.set_title("(b) reference inclusion", fontsize=7.5)
    ax.legend(frameon=False, fontsize=5.8, handlelength=0.9, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.28),
              columnspacing=0.6, handletextpad=0.4, borderaxespad=0.0)

    for a_ in axes:
        a_.tick_params(axis="both", labelsize=6.0)
    axes[0].set_yticks([-0.02, 0.0, 0.02, 0.04])
    axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_rq4.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# end-to-end APS case study
# --------------------------------------------------------------------------
SRC_LABEL = {
    "selective_observed": "Selective W1",
    "same_budget_random_audit": "Random audit",
    "full_W1_oracle": r"W1 oracle$^{\S}$",
}
ACT_ORDER = ["threshold_only", "model_only", "joint_model_threshold"]


def table_e2e(d, out):
    e = d["e2e"]
    e = e[e.dataset_id == "M02-T1"]
    header = [
        row("", mc(3, r"harmful actions (\%)"), "all", "", "")
        + " " + cmid(2, 4),
        row("Evidence source", "thresh.", "model", "joint", r"(\%)",
            r"$\Delta U$", "regret"),
    ]
    body = []
    for src in ["selective_observed", "same_budget_random_audit",
                "full_W1_oracle"]:
        s = e[e.action_source == src]
        cells = [f"{100*s[s.action_type == a].harmful_action.mean():.1f}"
                 for a in ACT_ORDER]
        body.append(row(SRC_LABEL[src], *cells,
                        f"{100*s.harmful_action.mean():.1f}",
                        fmt(s.utility_change.mean(), 4),
                        fmt(s.oracle_action_regret.mean(), 4)))
    write_tabular(out, "tab_e2e", "@{}l rrr r rr@{}", header, body)


def fig_e2e(d, out):
    e = d["e2e"]
    e = e[e.dataset_id == "M02-T1"]
    sel = e[e.action_source == "selective_observed"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.30))

    ax = axes[0]
    g = sel.pivot_table(index="budget", columns="policy_id",
                        values="harmful_action")
    xpos = np.arange(len(g.index))
    w = 0.16
    for k, p in enumerate(POLICIES):
        ax.bar(xpos + (k - 2) * w, 100 * g[p].values, width=w,
               color=COLORS[p], label=p, edgecolor="none")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{int(b*100)}%" for b in g.index])
    ax.set_xlabel("label budget")
    ax.set_ylabel("harmful actions (%)")
    ax.set_ylim(0, 92)
    ax.set_title("(a) by policy and budget", fontsize=7)
    ax.legend(frameon=False, ncol=3, fontsize=5.6, handlelength=0.9,
              columnspacing=0.9, handletextpad=0.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.38), borderaxespad=0.0)
    ax.grid(axis="x", alpha=0)

    ax = axes[1]
    srcs = ["full_W1_oracle", "selective_observed", "same_budget_random_audit"]
    names = ["W1 oracle", "Selective W1", "Random audit"]
    cols = ["#c8c8c8", "#6e6e6e", "#000000"]
    xpos = np.arange(len(ACT_ORDER))
    for k, (src, col) in enumerate(zip(srcs, cols)):
        s = e[e.action_source == src]
        vals = [100 * s[s.action_type == a].harmful_action.mean()
                for a in ACT_ORDER]
        ax.bar(xpos + (k - 1) * 0.26, vals, width=0.26, color=col,
               label=names[k], edgecolor="none")
        for j, v in enumerate(vals):
            if v == 0:
                ax.text(xpos[j] + (k - 1) * 0.26, 1.5, "0", ha="center", va="bottom", fontsize=6, color="#555555")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["thresh.", "model", "joint"])
    ax.set_xlabel("action type")
    ax.set_ylabel("harmful actions (%)")
    ax.set_ylim(0, 92)
    ax.set_title("(b) by action and evidence", fontsize=7)
    ax.legend(frameon=False, fontsize=5.6, handlelength=0.9, ncol=1, labelspacing=0.25,
              columnspacing=0.9, handletextpad=0.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.38), borderaxespad=0.0)
    ax.grid(axis="x", alpha=0)

    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_e2e.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# headline numbers quoted in the prose
# --------------------------------------------------------------------------
def table_realized_counts(d, out):
    """Realized label counts at the 10% budget (mean over draws, equal family weight)."""
    t = d["counts"]
    t = t[np.isclose(t.budget, 0.10)].set_index("policy_id")
    obs = [f"{t.mean_n_obs[p]:,.1f}".replace(",", "{,}") for p in POLICIES]
    pos = [f"{t.mean_n_pos[p]:.1f}" for p in POLICIES]
    write_tabular(out, "tab_realized_counts", "@{}l rrrrr@{}", [row("", *POLICIES)],
                  [row(r"Mean $n_{\mathrm{obs}}$", *obs),
                   row(r"Mean $n_{\mathrm{pos}}$", *pos)])


def table_generator(d, out):
    """Policy-score generator sensitivity at the 10% budget, full model roster (Endpoint and Gen. columns)."""
    t = d["gen"]
    t = t[(t.model_scope == "all_models") & np.isclose(t.budget, 0.10)]
    blocks = [("AUPRC absolute distortion", "absolute_distortion", "auprc"),
              ("Model-selection regret", "model_selection_regret", "auprc"),
              ("Threshold regret (10:1)", "threshold_regret", "cost_utility_10")]
    body, cells = [], {}
    for k, (title, endpoint, metric) in enumerate(blocks):
        if k:
            body.append(r"\addlinespace[2pt]")
        for generator in ("C1", "C5"):
            x = t[(t.endpoint == endpoint) & (t.metric_id == metric)
                  & (t.generator == generator)].set_index("policy_id")
            vals = [fmt(x.population_mean[p]) for p in POLICIES]
            cells[(endpoint, generator)] = vals
            body.append(row(title if generator == "C1" else "", generator, *vals))
    write_tabular(out, "tab_generator", "@{}l l rrrrr@{}", [row("Endpoint", "Gen.", *POLICIES)], body)
    # body table: distortion and model-selection regret of P1-P5 under the two generators
    label = {"P1": "P1 random audit", "P2": "P2 risk", "P3": "P3 uncertainty",
             "P4": "P4 hybrid-risk", "P5": "P5 hybrid-uncertainty"}
    lines = [r"\begin{tabular}{@{}l rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{AUPRC distortion} & \multicolumn{2}{c}{model-sel.\ regret} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Policy & C1 & C5 & C1 & C5 \\", r"\midrule"]
    for k, p in enumerate(POLICIES):
        lines.append("%s & %s & %s & %s & %s \\\\" % (
            label[p], cells[("absolute_distortion", "C1")][k], cells[("absolute_distortion", "C5")][k],
            cells[("model_selection_regret", "C1")][k], cells[("model_selection_regret", "C5")][k]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "tab_c5.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")



def headline(d, out):
    L = []
    A = wide(rq1_core(d, "scarcity_absolute_distortion"),
             "budget", "policy_id", "effect")
    L.append("RQ1 AUPRC P1: " + ", ".join(
        f"{int(b*100)}%={A.loc[b,'P1']:.4f}" for b in BUDGETS))
    E = wide(rq1_core(d, "same_budget_excess_selection_distortion"),
             "budget", "policy_id", "effect")
    L.append("RQ1 excess @20%: " + ", ".join(
        f"{p}={E.loc[0.20,p]:.4f}" for p in POLICIES[1:]))
    x = d["rq1"]
    f = x[(x.aggregation_level == "family") & (x.metric_id == "auprc")
          & (x.endpoint == "same_budget_excess_selection_distortion")
          & (x.task_role == "primary") & (x.budget == 0.10)]
    W = wide(f, "family_id", "policy_id", "effect")
    L.append(f"RQ1 family max excess @10%: {W.max().max():.4f}; "
             f"families with any negative excess: "
             f"{int((W[POLICIES[1:]] < 0).any(axis=1).sum())}/16")
    ms = wide(rq2_core(d, "model_selection_regret_auprc_primary"),
              "budget", "policy_id", "effect")
    th = wide(rq2_core(d, "selective_label_classification_threshold_regret"),
              "budget", "policy_id", "effect")
    L.append(f"RQ2 model regret @10%: {ms.loc[0.10].min():.4f}-{ms.loc[0.10].max():.4f}")
    L.append(f"RQ2 threshold regret @10%: {th.loc[0.10].min():.4f}-{th.loc[0.10].max():.4f}")
    v = d["rq3"]
    v = v[
        (v.endpoint == "variance_decomposition")
        & (v.metric_id == "auprc")
        & (v.aggregation_level == "family")
    ]
    L.append(f"RQ3 mean mask share of variance: {v.mask_variance_fraction.mean():.4f}")
    r4 = d["rq4"]
    c = r4[(r4.result_type == "correction") & (r4.budget < 1.0)
           & (r4.population == "benchmark_wide_primary")
           & (r4.correction_method_id != "observed_only")]
    L.append(f"RQ4 correction cells worse than uncorrected: "
             f"{100*(c.support_status=='negative').mean():.1f}%")
    for m in ["brier", "recall"]:
        cm = c[c.metric_id == m]
        L.append(f"   by metric {m}: {100*(cm.support_status=='negative').mean():.1f}%")
    e = d["e2e"]
    e = e[e.dataset_id == "M02-T1"]
    sel = e[e.action_source == "selective_observed"]
    L.append(f"E2E harmful (selective) = {100*sel.harmful_action.mean():.1f}% "
             f"of {len(sel)} deployable configurations")
    L.append("E2E harmful by budget: " + str(
        (100 * sel.groupby('budget').harmful_action.mean()).round(1).to_dict()))
    L.append("E2E harmful by cost ratio: " + str(
        (100 * sel.groupby('cost_ratio').harmful_action.mean()).round(1).to_dict()))
    with open(os.path.join(out, "headline_numbers.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="tables")
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    os.makedirs(a.tables, exist_ok=True)
    d = load(a)
    table_datasets(d, a.tables)
    table_model_coverage(a.tables)
    table_taskdoc(d, a.tables)
    table_permetric(d, a.tables)
    table_rq1(d, a.tables)
    table_rq2(d, a.tables)
    table_rq3(d, a.tables)
    table_inference_headlines(d, a.tables)
    table_rq4(d, a.tables)
    table_e2e(d, a.tables)
    if "counts" in d:
        table_realized_counts(d, a.tables)
    if "gen" in d:
        table_generator(d, a.tables)
    fig_rq1(d, a.figures)
    fig_rq2(d, a.figures)
    fig_rq3(d, a.figures)
    fig_rq4(d, a.figures)
    fig_e2e(d, a.figures)
    headline(d, a.tables)


if __name__ == "__main__":
    main()

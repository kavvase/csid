"""Consolidated paper figures and tables."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from .centering_validation import SAMPLE_SIZES, SOFT_CAP_CASE
from .concordance import plot_concordance_thresholds, plot_conditional_odds
from .synthetic import plot_cardinality_confounding, plot_synthetic_detection_power
from .universe import build_item_universe_coefficient_comparisons, plot_item_universe_coefficient_scatter

DATASET_DIRS = {
    "Complete Journey": "complete-journey",
    "Ta-Feng": "ta-feng",
    "Instacart": "instacart",
}

CATEGORY_DESCRIPTIONS = {
    "Complete Journey": "20 predefined product_category values",
    "Ta-Feng": "Top 20 two-digit PRODUCT_SUBCLASS codes",
    "Instacart": "Top 20 aisles (30,000-user subsample)",
}

BENCHMARK_DECOMPOSITION_COLUMNS = [
    "baseline_pearson",
    "pl_pearson",
    "csid_pearson",
    "baseline_bias_correction",
    "pl_bias_correction",
    "csid_bias_correction",
]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _item_universe_table(universe: Path) -> pd.DataFrame:
    stability = _read(universe / "item_universe_coefficient_stability.csv")
    deprojection = _read(universe / "item_universe_deprojection_stability.csv")
    transfer = _read(universe / "item_universe_transfer_primary.csv")
    if stability.empty or deprojection.empty or transfer.empty:
        return pd.DataFrame()

    pair = stability[(stability["order"] == 2) & (stability["filter"] == "all")][
        ["context_categories", "pearson"]
    ].rename(columns={"pearson": "pair_pearson"})
    triple = stability[(stability["order"] == 3) & (stability["filter"] == "top25%")][
        ["context_categories", "pearson"]
    ].rename(columns={"pearson": "triple_pearson_top25"})
    deprojection = deprojection[["context_categories", "pearson"]].rename(
        columns={"pearson": "deprojection_pearson"}
    )
    transfer = transfer[["context_categories", "delta_ccc"]].rename(
        columns={"delta_ccc": "csid_minus_baseline_ccc"}
    )
    return (
        pair.merge(triple, on="context_categories", validate="one_to_one")
        .merge(deprojection, on="context_categories", validate="one_to_one")
        .merge(transfer, on="context_categories", validate="one_to_one")
        .sort_values("context_categories")
        .reset_index(drop=True)
    )


def _pair_example(frame: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    keep = (
        (frame["item_1"].astype(str).eq(a) & frame["item_2"].astype(str).eq(b))
        | (frame["item_1"].astype(str).eq(b) & frame["item_2"].astype(str).eq(a))
    )
    return frame[keep].head(1)


def _plot_soft_cap_rmse(population: pd.DataFrame, finite: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = (("#0072B2", "o"), ("#00866A", "^"), ("#B64B00", "s"))
    pair_methods = ("Centered Ising", "Centered WA-2", "CSID-2")
    triple_methods = ("Centered WA-3", "CSID-3")
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.112, right=0.979, top=0.891, bottom=0.28, wspace=0.13)
    axes[0].set_title("Pair coefficients", fontsize=10)
    axes[1].set_title("Triple coefficients", fontsize=10)
    axes[0].set_ylabel("Coefficient RMSE", fontsize=9)
    for axis, methods, panel_styles in zip(axes, (pair_methods, triple_methods), (styles, styles[1:]), strict=True):
        axis.set(xscale="log", yscale="log")
        for method, (color, marker) in zip(methods, panel_styles, strict=True):
            data = finite.loc[finite["method"].eq(method)].sort_values("n_baskets")
            mean = data["mean"].to_numpy()
            axis.errorbar(
                data["n_baskets"], mean, yerr=[mean - data["mc_low"], data["mc_high"] - mean],
                fmt=f"{marker}-", color=color, markersize=4, linewidth=1.15, elinewidth=0.8, capsize=2.5,
            )
            floor = population.loc[population["method"].eq(method), "mean"].item()
            if floor >= 1.0e-10:
                axis.axhline(floor, linestyle=":", linewidth=0.8, color=color, alpha=0.85)
        axis.set_xticks(SAMPLE_SIZES, [r"$10^4$", r"$10^5$", r"$10^6$"])
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=0.24)
    figure.supxlabel("Number of baskets", y=0.107, fontsize=9)
    legend = [Line2D([], [], color=color, marker=marker) for color, marker in styles]
    figure.legend(
        legend, ("Centered Ising", "Centered WA", "CSID"), loc="lower center",
        bbox_to_anchor=(0.5, -0.013), ncol=3, frameon=False, fontsize=9,
    )
    figure.savefig(output, dpi=180)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)


def build_paper_outputs(results_root: str | Path, output_dir: str | Path) -> dict[str, str]:
    root, output = Path(results_root), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    synthetic = root / "synthetic"
    cardinality = _read(synthetic / "cardinality_confounding_summary.csv")
    power = _read(synthetic / "detection_summary.csv")
    saturation = _read(synthetic / "saturation_summary.csv")
    saturation_paired = _read(synthetic / "saturation_paired_differences.csv")
    if not cardinality.empty:
        plot_cardinality_confounding(cardinality, output / "cardinality_confounding.png")
        cardinality.to_csv(tables / "table1_cardinality_confounding.csv", index=False)
    if not power.empty:
        plot_synthetic_detection_power(power, output / "synthetic_detection_power.png")
        plot_synthetic_detection_power(power, output / "synthetic_detection_power.pdf")
        power.to_csv(tables / "table2_synthetic_detection.csv", index=False)
    if not saturation.empty:
        saturation.assign(
            method=saturation["method"].replace({"CSID-3 deprojected": "Reweighted CSID-2"})
        ).to_csv(tables / "table3_saturation_recovery.csv", index=False)
    if not saturation_paired.empty:
        saturation_paired.to_csv(tables / "table3_saturation_paired_differences.csv", index=False)

    sweeps: dict[str, pd.DataFrame] = {}
    examples: dict[str, pd.DataFrame] = {}
    metadata_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []
    concordance_rows: list[dict[str, object]] = []
    average_diagnostic_rows: list[dict[str, object]] = []
    decomposition_rows: list[dict[str, object]] = []
    full_transfer_rows: list[dict[str, object]] = []
    correction_rows: list[pd.DataFrame] = []
    transfer_rows: list[pd.DataFrame] = []

    for label, directory in DATASET_DIRS.items():
        ds = root / directory
        benchmark_sweep = _read(ds / "external_benchmark_sweep.csv")
        sweep = (
            benchmark_sweep
            if not benchmark_sweep.empty
            else _read(ds / "concordance_threshold_sweep.csv")
        )
        example = _read(ds / "conditional_odds_examples.csv")
        if not sweep.empty:
            sweeps[label] = sweep
        if not example.empty:
            examples[label] = example

        metadata_path = ds / "metadata.json"
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata_rows.append(
                {
                    "dataset": label,
                    "baskets": meta["baskets"],
                    "H1": meta["h1_baskets"],
                    "H2": meta["h2_baskets"],
                    "categories": meta["categories"],
                    "selected_categories": CATEGORY_DESCRIPTIONS[label],
                    "triple_min_count": meta["analysis_config"]["triple_min_count"],
                    "mean_basket_size": meta["mean_basket_size"],
                }
            )

        stability = _read(ds / "temporal_stability.csv")
        loco = _read(ds / "temporal_stability_loco.csv")
        if not stability.empty:
            row = stability[stability["filter"].eq("top25%")].iloc[0].to_dict()
            row["dataset"] = label
            if not loco.empty:
                row["pearson_loco_min"] = float(loco["pearson"].min())
                row["pearson_loco_max"] = float(loco["pearson"].max())
            stability_rows.append(row)

        benchmark_primary = _read(ds / "external_benchmark_primary.csv")
        benchmark_loco = _read(ds / "external_benchmark_loco.csv")
        if not benchmark_primary.empty:
            row = benchmark_primary.iloc[0].to_dict()
            loco_min = (
                float(benchmark_loco["csid_minus_pl_ccc"].min())
                if not benchmark_loco.empty
                else row.get("csid_minus_pl_ccc_loco_min", float("nan"))
            )
            loco_max = (
                float(benchmark_loco["csid_minus_pl_ccc"].max())
                if not benchmark_loco.empty
                else row.get("csid_minus_pl_ccc_loco_max", float("nan"))
            )
            concordance_rows.append(
                {
                    "dataset": label,
                    "selected_triples": int(row["selected_triples"]),
                    "n_layers": int(row["n_layers"]),
                    "baseline_ccc": row["baseline_ccc"],
                    "pl_ccc": row["pl_ccc"],
                    "wa_ccc": row.get("wa_ccc", float("nan")),
                    "csid_ccc": row["csid_ccc"],
                    "csid_minus_wa_ccc": row.get("csid_minus_wa_ccc", float("nan")),
                    "csid_minus_pl_ccc": row["csid_minus_pl_ccc"],
                    "loco_min": loco_min,
                    "loco_max": loco_max,
                }
            )
            if "wa_shared_sd_ratio" in row:
                average_diagnostic_rows.append(
                    {
                        "dataset": label,
                        **{key: row[key] for key in (
                            "wa_shared_sd_ratio", "wa_csid_weighted_pearson",
                            "wa_ccc", "wa_without_shared_ccc", "csid_ccc",
                        )},
                    }
                )
            decomposition_rows.append(
                {
                    "dataset": label,
                    **{column: row[column] for column in BENCHMARK_DECOMPOSITION_COLUMNS},
                }
            )

        full_transfer = _read(ds / "full_transfer_summary.csv")
        if not full_transfer.empty:
            row = full_transfer.iloc[0].to_dict()
            row["dataset"] = label
            full_transfer_rows.append(row)

        corrections = _read(ds / "pair_deprojection.csv")
        if not corrections.empty:
            if label == "Complete Journey":
                chosen = pd.concat(
                    [
                        _pair_example(corrections, "FLUID MILK PRODUCTS", "COLD CEREAL"),
                        _pair_example(corrections, "SOUP", "CRACKERS/MISC BKD FD"),
                    ]
                )
            elif label == "Ta-Feng":
                chosen = pd.concat(
                    [_pair_example(corrections, "51", "54"), _pair_example(corrections, "73", "47")]
                )
            else:
                chosen = pd.concat(
                    [
                        _pair_example(corrections, "fresh herbs", "cereal"),
                        _pair_example(corrections, "packaged cheese", "lunch meat"),
                    ]
                )
            if chosen.empty:
                chosen = corrections.head(2)
            chosen = chosen.copy()
            chosen.insert(0, "dataset", label)
            correction_rows.append(chosen)

        transfer = _read(ds / "pair_deprojection_transfer.csv")
        if not transfer.empty:
            transfer = transfer.copy()
            transfer.insert(0, "dataset", label)
            transfer_rows.append(transfer)

    if sweeps:
        plot_concordance_thresholds(sweeps, output / "concordance_threshold_validation.png")
    if examples:
        plot_conditional_odds(examples, output / "conditional_odds_lambda_validation.png")

    pd.DataFrame(metadata_rows).to_csv(tables / "table4_datasets.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(tables / "table5_stability.csv", index=False)
    if concordance_rows:
        pd.DataFrame(concordance_rows).to_csv(tables / "table6_concordance.csv", index=False)
    if average_diagnostic_rows:
        pd.DataFrame(average_diagnostic_rows).to_csv(tables / "weighted_average_diagnostic.csv", index=False)
    if decomposition_rows:
        pd.DataFrame(decomposition_rows).to_csv(
            tables / "table7_concordance_decomposition.csv",
            index=False,
        )
    if correction_rows:
        pd.concat(correction_rows, ignore_index=True).to_csv(tables / "table8_pair_deprojection.csv", index=False)
    if transfer_rows:
        pd.concat(transfer_rows, ignore_index=True).to_csv(
            tables / "table9_pair_deprojection_transfer.csv",
            index=False,
        )
    if full_transfer_rows:
        pd.DataFrame(full_transfer_rows).to_csv(
            tables / "table11_full_transfer.csv",
            index=False,
        )

    universe = root / "item-universe-expansion"
    audit_png = universe / "item_universe_expansion.png"
    audit_pdf = audit_png.with_suffix(".pdf")
    if audit_png.exists():
        shutil.copy2(audit_png, output / "item_universe_expansion.png")
        if audit_pdf.exists():
            shutil.copy2(audit_pdf, output / "item_universe_expansion.pdf")
    else:
        coefficients = _read(universe / "item_universe_coefficients.csv")
        if not coefficients.empty:
            pair_comparison, triple_comparison = build_item_universe_coefficient_comparisons(coefficients)
            if not pair_comparison.empty and not triple_comparison.empty:
                plot_item_universe_coefficient_scatter(
                    pair_comparison,
                    triple_comparison,
                    output / "item_universe_expansion.png",
                )
    universe_table = _item_universe_table(universe)
    if not universe_table.empty:
        universe_table.to_csv(tables / "table10_item_universe_stability.csv", index=False)
    sensitivity = _read(root / "robustness" / "sensitivity_summary.csv")
    if not sensitivity.empty:
        sensitivity.to_csv(tables / "table12_sensitivity.csv", index=False)
    scaling = _read(universe / "candidate-scaling" / "candidate_scaling.csv")
    if not scaling.empty:
        scaling.to_csv(tables / "table13_candidate_scaling.csv", index=False)

    manifest = {
        "figure1": str(output / "cardinality_confounding.png"),
        "figure2": str(output / "synthetic_detection_power.png"),
        "figure3": str(output / "concordance_threshold_validation.png"),
        "figure4": str(output / "conditional_odds_lambda_validation.png"),
        "figure5": str(output / "item_universe_expansion.png"),
        "tables": str(tables),
    }
    centering_dir = synthetic / "centering_validation"
    if centering_dir.is_dir():
        condition, potential, sigma = SOFT_CAP_CASE
        population = pd.read_csv(centering_dir / "population_rmse.csv")
        finite = pd.read_csv(centering_dir / "finite_sample_rmse.csv")
        paired = pd.read_csv(centering_dir / "finite_sample_paired.csv")
        population = population.loc[population["potential"].eq(potential)]
        finite = finite.loc[finite["condition"].eq(condition)]
        paired = paired.loc[paired["condition"].eq(condition)]
        population.to_csv(tables / "table14_centering_population.csv", index=False)
        finite.to_csv(tables / "appendix_centering_finite_sample_rmse.csv", index=False)
        paired.to_csv(tables / "appendix_centering_finite_sample_paired.csv", index=False)
        figure_c1 = output / "centering_validation_soft_cap.png"
        _plot_soft_cap_rmse(population.loc[population["sigma_h"].eq(sigma)], finite, figure_c1)
        manifest["figureC1"] = str(figure_c1)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

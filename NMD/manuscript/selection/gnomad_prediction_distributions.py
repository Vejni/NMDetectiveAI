"""
Fig. 6a: Distribution of NMDetectiveAI predictions on rare gnomAD variants.
Shows 3-component Gaussian mixture model fit for rare stop-gain variants.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from loguru import logger

from NMD.analysis.gnomad_classification import (
    gmm_parameter_table,
    load_classified_rare_ptcs,
)
from NMD.manuscript import figstyle
from NMD.config import (
    FIGURES_DIR,
    TABLES_DIR,
    COLOURS
)

FONT_SIZES = dict(
    panel_label=20,
    axis_label=16,
    tick_label=14,
    legend=14,
)


def load_and_prepare_data():
    """
    Load gnomAD variant predictions for rare variants.
    
    Returns:
        Dictionary with data for rare variants
    """
    variants, classification, exclusion_summary = load_classified_rare_ptcs()
    predictions = variants['NMDetectiveAI_prediction'].to_numpy()
    pred_class = variants['ai_category'].map(
        {'Evading': 0, 'Intermediate': 1, 'Triggering': 2}
    ).to_numpy()

    logger.info(f"Rare eligible variants: {len(predictions)} samples")
    logger.info(
        f"  Thresholds: {classification.thresholds[0]:.3f}, "
        f"{classification.thresholds[1]:.3f}"
    )

    return {
        'rare': {
            'predictions': predictions,
            'gmm': classification.model,
            'thresholds': classification.thresholds,
            'components': {
                'means': classification.means,
                'stds': classification.standard_deviations,
                'weights': classification.weights,
            },
            'pred_class': pred_class,
            'parameters': gmm_parameter_table(classification),
        },
        'exclusion_summary': exclusion_summary,
    }


def save_source_data(data, output_file):
    """
    Save source data as CSV file.
    
    Args:
        data: Dictionary with data for rare variants
        output_file: Full path to the output CSV file
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Process rare variant data only
    if True:
        var_type = 'rare'
        var_data = data[var_type]
        predictions = var_data['predictions']
        pred_class = var_data['pred_class']
        mu1, mu2, mu3 = var_data['components']['means']
        std1, std2, std3 = var_data['components']['stds']
        w1, w2, w3 = var_data['components']['weights']
        threshold1, threshold2 = var_data['thresholds']
        
        # Distribution data (histogram bins + GMM components)
        hist, bin_edges = np.histogram(predictions, bins=100, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # GMM density at bin centers
        x = np.linspace(predictions.min(), predictions.max(), 200)
        x_2d = x.reshape(-1, 1)
        logprob = var_data['gmm'].score_samples(x_2d)
        pdf = np.exp(logprob)
        
        dist_df = pd.DataFrame({
            'bin_center': bin_centers,
            'histogram_density': hist
        })
        
        gmm_df = pd.DataFrame({
            'x': x,
            'total_density': pdf
        })
        
        # Component parameters
        comp_df = var_data['parameters'].rename(
            columns={'standard_deviation': 'std'}
        )
        
        thresh_df = pd.DataFrame({
            'threshold': ['evading/intermediate', 'intermediate/triggering'],
            'value': [threshold1, threshold2]
        })
        
        # Combine all data into single CSV
        # Add section headers for clarity
        result_data = []
        
        # Histogram section
        result_data.append(pd.DataFrame({'section': ['HISTOGRAM_DATA']}))
        result_data.append(dist_df)
        result_data.append(pd.DataFrame())  # blank row
        
        # GMM density section
        result_data.append(pd.DataFrame({'section': ['GMM_DENSITY']}))
        result_data.append(gmm_df)
        result_data.append(pd.DataFrame())  # blank row
        
        # Component parameters section
        result_data.append(pd.DataFrame({'section': ['GMM_COMPONENTS']}))
        result_data.append(comp_df)
        result_data.append(pd.DataFrame())  # blank row
        
        # Thresholds section
        result_data.append(pd.DataFrame({'section': ['THRESHOLDS']}))
        result_data.append(thresh_df)

        result_data.append(pd.DataFrame())
        result_data.append(pd.DataFrame({'section': ['TRANSCRIPT_ELIGIBILITY']}))
        result_data.append(data['exclusion_summary'])
        
        final_df = pd.concat(result_data, ignore_index=True)
        final_df.to_csv(output_file, index=False)
    
    logger.info(f"Saved source data to {output_file}")


EVADING_COLOR, INTERMEDIATE_COLOR, TRIGGERING_COLOR = COLOURS[2], COLOURS[1], COLOURS[6]


def read_source_data(path) -> dict:
    """Split the submitted sectioned CSV (HISTOGRAM_DATA, GMM_DENSITY, ...) into tables."""
    raw = pd.read_csv(path)
    sections, current = {}, None
    for _, row in raw.iterrows():
        if isinstance(row["section"], str):
            current = row["section"]
            sections[current] = []
        elif current is not None and row.drop("section").notna().any():
            sections[current].append(row)
    frame = {k: pd.DataFrame(v) for k, v in sections.items()}
    return {
        "histogram": frame["HISTOGRAM_DATA"][["bin_center", "histogram_density"]].astype(float),
        "mixture": frame["GMM_DENSITY"][["x", "total_density"]].astype(float),
        "components": frame["GMM_COMPONENTS"][["component", "mean", "std", "weight"]]
        .assign(**{c: lambda d, c=c: d[c].astype(float) for c in ("mean", "std", "weight")}),
        "thresholds": frame["THRESHOLDS"][["threshold", "value"]].assign(value=lambda d: d["value"].astype(float)),
        "eligibility": frame["TRANSCRIPT_ELIGIBILITY"][["transcript_geometry_status", "variants", "transcripts"]],
    }


def plot_from_tables(tables: dict):
    """Fig. 6a: histogram of NMDetective-AI predictions for rare gnomAD PTCs, three-component
    Gaussian mixture (total and weighted components) and the two thresholds between components."""
    fig, ax = figstyle.figure("Fig6", "a")
    hist, mixture, comps = tables["histogram"], tables["mixture"], tables["components"]
    thresholds = tables["thresholds"]["value"].tolist()
    eligible = tables["eligibility"]
    n_variants = int(float(eligible.loc[eligible["transcript_geometry_status"].eq("eligible"), "variants"].iloc[0]))

    width = float(np.median(np.diff(hist["bin_center"])))
    ax.bar(hist["bin_center"], hist["histogram_density"], width=width, color="gray", alpha=0.6,
           linewidth=0, label=f"PTCs (n = {n_variants:,})")
    ax.plot(mixture["x"], mixture["total_density"], color="black", linewidth=1.0, label="Mixture", zorder=10)
    x = mixture["x"].to_numpy()
    rows = []
    for (_, comp), color, label in zip(comps.sort_values("mean").iterrows(),
                                        (EVADING_COLOR, INTERMEDIATE_COLOR, TRIGGERING_COLOR),
                                        ("Evading", "Intermediate", "Triggering")):
        density = comp["weight"] * np.exp(-0.5 * ((x - comp["mean"]) / comp["std"]) ** 2) / (comp["std"] * np.sqrt(2 * np.pi))
        ax.plot(x, density, "--", color=color, linewidth=0.9, label=label)
        rows.append(pd.DataFrame({"component": comp["component"], "x": x, "weighted_density": density}))
    for value, color in zip(thresholds, (EVADING_COLOR, TRIGGERING_COLOR)):
        ax.axvline(value, color=color, linestyle=":", linewidth=0.8, zorder=5)
        ax.text(value + 0.03, 0.98, f"{value:.2f}".replace("-", "\u2212"), transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=figstyle.SMALL_PT)
    ax.set_xlabel("NMDetective-AI prediction")
    ax.set_ylabel("Density")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in (labels[-1], "Mixture", "Evading", "Intermediate", "Triggering")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
               ncol=3, handlelength=1.4, columnspacing=0.8)

    figstyle.attach_data(fig, {
        "6a histogram": hist.rename(columns={"bin_center": "bin centre", "histogram_density": "density"}),
        "6a mixture": mixture.rename(columns={"total_density": "mixture density"}),
        "6a components": pd.concat(rows, ignore_index=True).rename(columns={"weighted_density": "weighted component density"}),
        "6a parameters": comps.rename(columns={"std": "standard deviation"}),
        "6a thresholds": tables["thresholds"],
        "6a n": eligible.rename(columns={"transcript_geometry_status": "transcript geometry"}),
    })
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 6a; with regenerate False the submitted source data are plotted unchanged."""
    from NMD.manuscript.output import get_paths

    paths = get_paths(script_name="gnomad_prediction_distributions",
                      figure_label=figure_label or "Fig6a", figure_number=figure_number or "Fig6")
    if regenerate or not paths.source_data.exists():
        data = load_and_prepare_data()
        save_source_data(data, paths.source_data)
    fig = plot_from_tables(read_source_data(paths.source_data))
    pdf = figstyle.save(fig, "Fig6", "a")
    logger.success(f"Fig. 6a saved: {pdf}")


if __name__ == "__main__":
    main()

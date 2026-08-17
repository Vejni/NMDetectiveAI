"""Plot DMS replicate comparisons after a paired output-read filter."""

from NMD.manuscript.supplementary.DMS_interreplicate_correlations_all import generate_panel


SCRIPT_NAME = "DMS_interreplicate_correlations_filtered"
MIN_OUTPUT_READS = 10


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS5b using variants with at least ten paired output reads."""
    generate_panel(
        figure_label,
        figure_number,
        regenerate,
        MIN_OUTPUT_READS,
        SCRIPT_NAME,
    )


if __name__ == "__main__":
    main()
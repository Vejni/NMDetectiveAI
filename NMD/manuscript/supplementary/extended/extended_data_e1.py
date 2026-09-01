"""Create Extended Data Fig. 1 from preprocessing statistics."""

from NMD.manuscript.supplementary import preprocessing_stats

SCRIPT_NAME = "extended_data_e1"
DPI = 300


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 1 through its preprocessing plotter."""
    preprocessing_stats.main(
        figure_label=figure_label,
        figure_number=figure_number,
        regenerate=regenerate,
    )


if __name__ == "__main__":
    main()
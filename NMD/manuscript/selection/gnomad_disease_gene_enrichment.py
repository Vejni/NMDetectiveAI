#!/usr/bin/env python3
"""
Manuscript figure: Disease gene NMD enrichment significance summary.

For genes classified as NMD-evading enriched (log_odds_t1 < 0) and
NMD-triggering enriched (log_odds_t1 > 0), the figure shows three bars each:

  Bar 1 – Test 1 nominal (p_value_t1 < 0.05):
      stacked: nominally-significant-only (lighter) + FDR-passing (darker) on top.
      The % of nominally-significant genes that pass FDR is annotated above the bar.
  Bar 2 – Test 1 sig & Test 2 n.s. (p_t1 < 0.05 & p_t2 >= 0.05):
      stacked: nominally-significant-only (lighter) + combined FDR-passing (darker) on top.
  Bar 3 – Pass both FDR thresholds (T1 & T2):
      single solid bar showing number of genes passing FDR for both tests.

Plus a single bar for non-significant genes (p >= 0.05 in both tests).

Direction is determined by the sign of log_odds_t1 throughout.
Depends on the supplementary table produced by gnomad_disease_genes.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from loguru import logger

from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.manuscript.selection import gnomad_disease_genes

SCRIPT_NAME = "gnomad_disease_gene_enrichment"

# Significance thresholds (mirror those in gnomad_disease_genes.py)
FDR_T1_THRESHOLD = gnomad_disease_genes.FDR_T1_THRESHOLD
FDR_T2_THRESHOLD = gnomad_disease_genes.FDR_T2_THRESHOLD

PVAL_NOMINAL = 0.05

FULL_TABLE = gnomad_disease_genes.SUPP_TABLE

# ─── Colours ──────────────────────────────────────────────────────────────────
EVADING_NOMINAL_COLOR    = '#ffc8c8'   # nominal only – pale pink
EVADING_FDR_COLOR        = '#ff9e9d'   # FDR-passing – stronger pink/red
BOTH_FDR_EVADING_COLOR   = "#fc4340"   # evading – combined FDR-passing

TRIGGERING_NOMINAL_COLOR  = '#d6f3ff'  # nominal only – pale blue
TRIGGERING_FDR_COLOR      = '#022778'  # FDR-passing – deep navy
BOTH_FDR_TRIGGERING_COLOR = "#091A3F"  # triggering – combined FDR-passing

NON_SIG_COLOR = '#d4d4d4'


# ─── Data helpers ─────────────────────────────────────────────────────────────

def load_stats() -> pd.DataFrame:
    """Load the precomputed gene-level stats from gnomad_disease_genes.py."""
    if not FULL_TABLE.exists():
        raise FileNotFoundError(
            f"Gene stats table not found at {FULL_TABLE}. "
            "Please run gnomad_disease_genes.py first."
        )
    logger.info(f"Loading gene stats from {FULL_TABLE}")
    df = pd.read_csv(FULL_TABLE)
    logger.info(f"Loaded stats for {len(df)} genes")
    return df


def build_counts(stats: pd.DataFrame) -> dict:
    """Compute per-bar counts for the grouped bar chart.

    Direction is classified by the sign of log_odds_t1 (canonical).

    Returns:
        Dict with 'evading', 'triggering', 'non_sig', and 'total' keys.
        Each direction dict contains:
            t1_fdr, t1_nominal_only, t1_sig_t2_ns_fdr, t1_sig_t2_ns_nom_only, combined_fdr, combined_nom_only.
    """
    evading    = stats['log_odds_t1'] < 0
    triggering = stats['log_odds_t1'] > 0

    def _counts_for(mask):
        sub = stats[mask]
        nom_t1 = sub['p_value_t1'] < PVAL_NOMINAL
        fdr_t1 = sub['p_value_fdr_t1'] < FDR_T1_THRESHOLD
        nom_t2 = sub['p_value_t2'] < PVAL_NOMINAL
        fdr_t2 = sub['p_value_fdr_t2'] < FDR_T2_THRESHOLD

        # Genes significant in Test1 (nominal) but not nominal in Test2
        t1_sig_t2_ns = nom_t1 & ~nom_t2

        # Genes passing both FDR thresholds with concordant effect direction.
        concordant_direction = (
            np.sign(sub['log_odds_t1']) == np.sign(sub['log_odds_t2'])
        )
        both_fdr = fdr_t1 & fdr_t2 & concordant_direction

        return {
            't1_fdr':          int(fdr_t1.sum()),
            't1_nominal_only': int((nom_t1 & ~fdr_t1).sum()),
            't2_fdr':          int(fdr_t2.sum()),
            't2_nominal_only': int((nom_t2 & ~fdr_t2).sum()),
            't1_sig_t2_ns_fdr':    int((t1_sig_t2_ns & both_fdr).sum()),
            't1_sig_t2_ns_nom_only': int((t1_sig_t2_ns & ~both_fdr).sum()),
            'both_fdr':        int(both_fdr.sum()),
        }

    non_sig = (~(stats['p_value_t1'] < PVAL_NOMINAL)) & (~(stats['p_value_t2'] < PVAL_NOMINAL))
    return {
        'evading':    _counts_for(evading),
        'triggering': _counts_for(triggering),
        'non_sig':    int(non_sig.sum()),
        'total':      len(stats),
    }


# ─── Plotting ──────────────────────────────────────────────────────────────────

def counts_from_source(source: pd.DataFrame) -> dict:
    """Rebuild the build_counts() dictionary from the submitted Fig. 6f source table."""
    counts = {'evading': {}, 'triggering': {}}
    for _, row in source.iterrows():
        if row['group'] == 'non_sig':
            counts['non_sig'] = int(row['count'])
        else:
            counts[row['group']][row['category']] = int(row['count'])
    nonzero = source[source['pct'] > 0]
    counts['total'] = int(round(float(np.median(nonzero['count'] * 100 / nonzero['pct']))))
    return counts


def plot_enrichment_summary(counts: dict):
    """Fig. 6f: number of ClinVar disease genes with nominal (P < 0.05) or FDR-significant enrichment
    of NMD-evading or NMD-triggering PTCs in Test 1, Test 2 and both tests (FDR, same direction)."""
    from matplotlib.legend_handler import HandlerTuple

    fig, ax = figstyle.figure("Fig6", "f")
    total = counts['total']
    width, step, gap = 0.7, 0.85, 0.6
    xs_ev = [0, step, 2 * step]
    x_ns = xs_ev[-1] + step + gap
    xs_tr = [x_ns + step + gap + i * step for i in range(3)]
    label_kw = dict(ha='center', va='bottom', fontsize=figstyle.SMALL_PT)

    def stacked(x, nominal, fdr, nominal_color, fdr_color):
        ax.bar(x, nominal, width, color=nominal_color, linewidth=0)
        ax.bar(x, fdr, width, bottom=nominal, color=fdr_color, linewidth=0)
        ax.text(x, nominal + fdr + 3, f'{fdr}/{nominal + fdr}', **label_kw)

    def solid(x, height, color):
        ax.bar(x, height, width, color=color, linewidth=0)
        ax.text(x, height + 3, str(height), **label_kw)

    ev, tr = counts['evading'], counts['triggering']
    solid(xs_ev[0], ev['both_fdr'], BOTH_FDR_EVADING_COLOR)
    stacked(xs_ev[1], ev['t2_nominal_only'], ev['t2_fdr'], EVADING_NOMINAL_COLOR, EVADING_FDR_COLOR)
    stacked(xs_ev[2], ev['t1_nominal_only'], ev['t1_fdr'], EVADING_NOMINAL_COLOR, EVADING_FDR_COLOR)
    ax.bar(x_ns, counts['non_sig'], width, color=NON_SIG_COLOR, linewidth=0)
    ax.text(x_ns, counts['non_sig'] + 3, str(counts['non_sig']), **label_kw)
    stacked(xs_tr[0], tr['t1_nominal_only'], tr['t1_fdr'], TRIGGERING_NOMINAL_COLOR, TRIGGERING_FDR_COLOR)
    stacked(xs_tr[1], tr['t2_nominal_only'], tr['t2_fdr'], TRIGGERING_NOMINAL_COLOR, TRIGGERING_FDR_COLOR)
    solid(xs_tr[2], tr['both_fdr'], BOTH_FDR_TRIGGERING_COLOR)

    top = max(ev['t1_nominal_only'] + ev['t1_fdr'], counts['non_sig'], tr['t1_nominal_only'] + tr['t1_fdr'])
    y_br = top * 1.12
    for xs, label, color in ((xs_ev, 'NMD-evading\nenriched', EVADING_FDR_COLOR),
                             (xs_tr, 'NMD-triggering\nenriched', TRIGGERING_FDR_COLOR)):
        x0, x1 = xs[0] - width / 2, xs[-1] + width / 2
        ax.plot([x0, x0, x1, x1], [y_br - top * 0.03, y_br, y_br, y_br - top * 0.03], color=color,
                linewidth=figstyle.LINE_PT, clip_on=False)
        ax.text((x0 + x1) / 2, y_br + top * 0.02, label, ha='center', va='bottom', color=color,
                fontsize=figstyle.BASE_PT)
    ax.set_ylim(0, y_br * 1.16)
    ax.set_xticks(xs_ev + [x_ns] + xs_tr,
                  ['Both', 'Test 2', 'Test 1', 'Not\nsignificant', 'Test 1', 'Test 2', 'Both'])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(xs_ev[0] - width, xs_tr[-1] + width)
    ax.set_ylabel(f'Disease genes (of {total} tested)')

    p = lambda c: mpatches.Patch(color=c, linewidth=0)
    handles = [(p(EVADING_NOMINAL_COLOR), p(TRIGGERING_NOMINAL_COLOR)),
               (p(EVADING_FDR_COLOR), p(TRIGGERING_FDR_COLOR)),
               (p(BOTH_FDR_EVADING_COLOR), p(BOTH_FDR_TRIGGERING_COLOR)),
               p(NON_SIG_COLOR)]
    labels = ['P < 0.05 only', f'FDR (Test 1 < {FDR_T1_THRESHOLD}, Test 2 < {FDR_T2_THRESHOLD})',
              'Both tests FDR, same direction', 'Not significant (P \u2265 0.05 in both)']
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc='outside lower center', ncol=2, handlelength=1.6, columnspacing=0.8)

    rows = []
    for direction, d in (('evading', ev), ('triggering', tr)):
        for test, nominal_key, fdr_key in (('Test 1', 't1_nominal_only', 't1_fdr'),
                                           ('Test 2', 't2_nominal_only', 't2_fdr')):
            rows.append({'direction': f'NMD-{direction} enriched', 'bar': test,
                         'genes P < 0.05 only': d[nominal_key], 'genes FDR-significant': d[fdr_key],
                         'genes total (bar height)': d[nominal_key] + d[fdr_key]})
        rows.append({'direction': f'NMD-{direction} enriched', 'bar': 'Both tests FDR, same direction',
                     'genes FDR-significant': d['both_fdr'], 'genes total (bar height)': d['both_fdr']})
    rows.append({'direction': 'neither', 'bar': 'Not significant (P >= 0.05 in both tests)',
                 'genes total (bar height)': counts['non_sig']})
    sheet = pd.DataFrame(rows)
    sheet['genes tested'] = total
    figstyle.attach_data(fig, {'6f': sheet})
    return fig


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Fig. 6f; with regenerate False the submitted source counts are plotted unchanged."""
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label or 'Fig6f', figure_number=figure_number or 'Fig6')
    if regenerate or not paths.source_data.exists():
        counts = build_counts(load_stats())
        rows = [{'group': d, 'category': k, 'count': v, 'pct': round(v / counts['total'] * 100, 2)}
                for d in ('evading', 'triggering') for k, v in counts[d].items()]
        rows.append({'group': 'non_sig', 'category': 'non_sig', 'count': counts['non_sig'],
                     'pct': round(counts['non_sig'] / counts['total'] * 100, 2)})
        pd.DataFrame(rows).to_csv(paths.source_data, index=False)
    counts = counts_from_source(pd.read_csv(paths.source_data))
    fig = plot_enrichment_summary(counts)
    pdf = figstyle.save(fig, 'Fig6', 'f')
    logger.success(f'Fig. 6f saved: {pdf}')


if __name__ == "__main__":
    main()

"""Publication-ready visualizations for statistical regression results."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import statsmodels.formula.api as smf

matplotlib.use('Agg')

# ---------------------------------------------------------------------------
# Styling constants
# ---------------------------------------------------------------------------
STYLE_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / 'configs'
    / 'plotting'
    / 'plt.mplstyle'
)
DPI = 150
ACCENT_COLOR = '#c44e52'
STRONG_COLOR = '#8b0000'
MARGINAL_COLOR = '#f0a500'
MUTED_COLOR = '#8c8c8c'
PALETTE_TREATMENT = {'0': '#7ea6c9', '1': '#c44e52'}
ANALYSIS_LABELS = {
    'dataset_change': 'Dataset Complexity',
    'large_vs_finetuned': 'Specialization',
    'small_vs_finetuned': 'Transfer Learning',
    'augmentation': 'Augmentation',
    'model_scale': 'Model Scale',
}
STAT_CASE_LABELS = {
    'raw': 'Raw Embeddings',
    'proto_no_prewhiten': 'Prototypes (no pre-whitening)',
    'proto_prewhiten': 'Prototypes (pre-whitened)',
}
METRIC_LABELS = {
    'total_spread': 'Total Spread',
    'mean_distance_to_centroid': 'Mean Dist. to Centroid',
    'std_distance_to_centroid': 'Std Dist. to Centroid',
    'density': 'Density',
    'effective_rank': 'Effective Rank',
    'n_components_90pct': r'N Components (90\%)',
    'participation_ratio': 'Participation Ratio',
    'participation_ratio_fast': 'Participation Ratio (fast)',
    'isotropy': 'Isotropy',
    'anisotropy_ratio': 'Anisotropy Ratio',
    'spectral_entropy': 'Spectral Entropy',
    'explained_var_ratio_top1': 'Expl. Var. Ratio (top-1)',
    'explained_var_ratio_top3': 'Expl. Var. Ratio (top-3)',
    'top_eigenvalue_ratio': 'Top Eigenvalue Ratio',
    'probing_accuracy': 'Probing Accuracy',
    'probing_recall': 'Probing Recall',
    'probing_precision': 'Probing Precision',
    'probing_f1': 'Probing F1',
}
METRIC_GROUPS = {
    'Spread / Distance': [
        'total_spread',
        'mean_distance_to_centroid',
        'std_distance_to_centroid',
        'density',
    ],
    'Dimensionality': [
        'effective_rank',
        'n_components_90pct',
        'participation_ratio',
        'participation_ratio_fast',
    ],
    'Spectral / Isotropy': [
        'isotropy',
        'spectral_entropy',
        'explained_var_ratio_top1',
        'explained_var_ratio_top3',
        'top_eigenvalue_ratio',
    ],
    'Probing': [
        'probing_accuracy',
        'probing_recall',
        'probing_precision',
        'probing_f1',
    ],
}
METRIC_ORDER = list(METRIC_LABELS.keys())
ANALYSIS_ORDER = [
    'dataset_change',
    'large_vs_finetuned',
    'small_vs_finetuned',
    'augmentation',
    'model_scale',
]
# Each entry: (list_of_analyses, output_tag).
# Finetuning comparisons share one figure (two columns, shared y-axis).
_PLOT_GROUPS = [
    (['dataset_change'], 'dataset_change'),
    (['large_vs_finetuned', 'small_vs_finetuned'], 'finetuned'),
    (['augmentation'], 'augmentation'),
    (['model_scale'], 'model_scale'),
]
STAT_CASE_ORDER = ['raw', 'proto_no_prewhiten', 'proto_prewhiten']
DATASET_LABELS = {
    'cifar10': 'CIFAR-10',
    'mnist': 'MNIST',
    'cifar100': 'CIFAR-100',
    'fashion_mnist': 'Fashion-MNIST',
    'tiny_imagenet': 'Tiny-ImageNet',
    'svhn': 'SVHN',
    'celeba': 'CelebA',
}


def _apply_style() -> None:
    plt.style.use(str(STYLE_PATH))
    sns.set_theme(style='whitegrid', palette='muted', font_scale=0.9)
    plt.rcParams.update(
        {
            'figure.dpi': DPI,
            'savefig.dpi': DPI,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'text.usetex': True,
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'Times'],
        }
    )


def _apply_times_font() -> None:
    """Times New Roman (TrueType, embedded) for text and math, no LaTeX needed."""
    plt.rcParams.update(
        {
            'text.usetex': False,
            'font.family': 'serif',
            'font.serif': ['Times New Roman'],
            'mathtext.fontset': 'custom',
            'mathtext.rm': 'Times New Roman',
            'mathtext.it': 'Times New Roman:italic',
            'mathtext.bf': 'Times New Roman:bold',
            'mathtext.fallback': 'stix',
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        }
    )


def _tex(s: str) -> str:
    """Escape underscores for LaTeX rendering."""
    return s.replace('_', r'\_')


def _sig_style(p_values):
    """Return per-row styling arrays for forest plot elements.

    Four thresholds (BW-robust via color + marker shape + fill):
      p < 0.01  → dark red, filled star     ('*'), thickest line
      p < 0.05  → red,      filled circle   ('o'), thick line
      p < 0.10  → gold,     filled diamond  ('D'), medium line
      p ≥ 0.10  → grey,     hollow square   ('s'), thin line
    """
    line_colors, lws, facecolors, edgecolors, markers, annotations = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for p in p_values:
        if p < 0.01:
            line_colors.append(STRONG_COLOR)
            lws.append(3.5)
            facecolors.append(STRONG_COLOR)
            edgecolors.append(STRONG_COLOR)
            markers.append('*')
            annotations.append('')
        elif p < 0.05:
            line_colors.append(ACCENT_COLOR)
            lws.append(2.5)
            facecolors.append(ACCENT_COLOR)
            edgecolors.append(ACCENT_COLOR)
            markers.append('o')
            annotations.append('')
        elif p < 0.10:
            line_colors.append(MARGINAL_COLOR)
            lws.append(1.8)
            facecolors.append(MARGINAL_COLOR)
            edgecolors.append(MARGINAL_COLOR)
            markers.append('D')
            annotations.append('')
        else:
            line_colors.append(MUTED_COLOR)
            lws.append(1.0)
            facecolors.append('none')
            edgecolors.append(MUTED_COLOR)
            markers.append('s')
            annotations.append('')
    return line_colors, lws, facecolors, edgecolors, markers, annotations


def _status_style(statuses):
    """Per-row styling by inference status (same arrays as :func:`_sig_style`).

    robust            → red,  filled circle  ('o'), thick line
    sample-sensitive  → gold, filled diamond ('D'), medium line
    null              → grey, hollow square  ('s'), thin line
    """
    out = ([], [], [], [], [], [])
    for st in statuses:
        if st == 'robust':
            vals = (ACCENT_COLOR, 2.5, ACCENT_COLOR, ACCENT_COLOR, 'o', '')
        elif st == 'sample-sensitive':
            vals = (MARGINAL_COLOR, 1.8, MARGINAL_COLOR, MARGINAL_COLOR, 'D', '')
        else:
            vals = (MUTED_COLOR, 1.0, 'none', MUTED_COLOR, 's', '')
        for lst, v in zip(out, vals):
            lst.append(v)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_regression_results(results_dir: str | Path) -> pl.DataFrame:
    """Load all regression parquets and concatenate into one DataFrame.

    Filename convention: stat__*{metric}__{stat_case}[___reg_type|__dataset].parquet.
    The stat_case is always immediately after the last "__" before the trailing tag.

    Examples:
        stat__effective_rank__raw.parquet              (legacy, no regression_type)
        stat__effective_rank__raw___pooled.parquet
        stat__effective_rank__raw___interaction.parquet
        stat__effective_rank__raw__cifar10.parquet      (within-dataset)
    """
    results_dir = Path(results_dir)
    frames = []
    for f in sorted(results_dir.glob('stat__*__*.parquet')):
        stem = f.stem  # e.g. "stat__effective_rank__raw___pooled"
        # Parse filename: stat__{metric}__{stat_case}[___type|__dataset]
        # The last "__" separates {stat_case}[___type__dataset] from {metric}
        # But metric may contain "__", so find the SECOND-TO-LAST "__".
        last_sep = stem.rfind('__')
        second_last_sep = stem[:last_sep].rfind('__')

        if second_last_sep < 4:  # "stat__" is 4 chars
            continue

        stat_case_with_tag = stem[last_sep + 2 :]  # e.g. "raw___pooled", "raw__cifar10"
        tag_sep_3 = stat_case_with_tag.rfind('___')

        if tag_sep_3 != -1:
            stat_case = stat_case_with_tag[:tag_sep_3]
            reg_type = stat_case_with_tag[tag_sep_3 + 3 :]
        else:
            tag_sep_2 = stat_case_with_tag.rfind('__')
            if tag_sep_2 != -1:
                stat_case = stat_case_with_tag[:tag_sep_2]
                reg_type = stat_case_with_tag[tag_sep_2 + 2 :]
            elif stat_case_with_tag in ('pooled', 'interaction'):
                stat_case = 'raw'
                reg_type = stat_case_with_tag
            else:
                stat_case = stem[second_last_sep + 2 : last_sep]
                reg_type = 'within'

        metric = stem[6:second_last_sep]

        df = pl.read_parquet(f)
        if 'regression_type' not in df.columns:
            df = df.with_columns(pl.lit(reg_type).alias('regression_type'))
        df = df.with_columns(
            pl.lit(metric).alias('metric'),
            pl.lit(stat_case).alias('stat_case_parsed'),
        )
        frames.append(df)

    if not frames:
        return pl.DataFrame()

    # Files written by different regression types carry different columns
    return pl.concat(frames, how='diagonal_relaxed')


def _fit_ols(df_pd, metric: str, extra_formula: str = ''):
    """Fit OLS with HC3 robust SEs. Returns the fitted model."""
    formula = f'{metric} ~ is_treatment{extra_formula}'
    return smf.ols(formula, data=df_pd).fit(cov_type='HC3')


# ---------------------------------------------------------------------------
# Figure 1 — Coefficient Forest Plot
# ---------------------------------------------------------------------------


# Colours of the SPAICOM logo (configs/hydra/plot_alignment.yaml)
FOREST_ALL = '#477BFF'  # pooled CI excludes 0 and the CI of every dataset excludes 0
FOREST_SOME = '#70D7D0'  # pooled CI excludes 0 but at least one dataset includes 0
FOREST_NULL = '#4D4D4D'  # pooled CI includes 0
FOREST_GROUP_LABELS = {
    'Spread / Distance': 'Spread',
    'Dimensionality': 'Dimension',
    'Spectral / Isotropy': 'Spectral',
    'Probing': 'Probing',
}


def _forest_layout(present: set, spacing: float = 1.0) -> tuple[dict, list]:
    """y position of each metric (grouped, with gaps) and the extent of each group."""
    ypos: dict[str, float] = {}
    groups = []
    y = 0.0
    for gname, ms in METRIC_GROUPS.items():
        ms = [m for m in ms if m in present]
        if not ms:
            continue
        y += 0.6 * spacing if ypos else 0.0
        y0 = y
        for m in ms:
            ypos[m] = y
            y += spacing
        groups.append((FOREST_GROUP_LABELS.get(gname, gname), y0, ypos[ms[-1]]))
    return ypos, groups


def _forest_left_labels(
    ax, ypos: dict, groups: list, spacing: float = 1.0, group_fontsize: float = 12
) -> None:
    """Metric labels on the y axis and group labels with a bracket further left."""
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels(
        [METRIC_LABELS.get(m, m).replace('\\%', '%') for m in ypos], fontsize=13
    )
    ax.set_ylim(max(ypos.values()) + 0.8 * spacing, -0.8 * spacing)
    # bracket just left of the widest metric label (measured on the rendered figure)
    fig = ax.figure
    fig.canvas.draw()
    inv = ax.transAxes.inverted()
    renderer = fig.canvas.get_renderer()
    xl = (
        min(
            inv.transform(t.get_window_extent(renderer))[0, 0]
            for t in ax.get_yticklabels()
        )
        - 0.03
    )
    for gname, ya, yb in groups:
        ax.plot(
            [xl, xl],
            [ya - 0.4 * spacing, yb + 0.4 * spacing],
            transform=ax.get_yaxis_transform(),
            color='#888888',
            lw=1.4,
            clip_on=False,
            solid_capstyle='butt',
        )
        ax.text(
            xl - 0.03,
            (ya + yb) / 2,
            gname,
            transform=ax.get_yaxis_transform(),
            rotation=90,
            ha='right',
            va='center',
            fontsize=group_fontsize,
            fontweight='bold',
            color='#444444',
            clip_on=False,
        )


def plot_forest(
    results_dir: str | Path,
    output_dir: str | Path,
    stat_cases: list | None = None,
    metrics: list | None = None,
) -> list[Path]:
    """Forest plot of the pooled paired-difference effects, one panel per condition.

    x = beta / control std, with the 95% CI (dyadic standard error). Colour and marker:
    blue circle = pooled CI excludes 0 and the CI of all datasets excludes 0; teal
    diamond = pooled CI excludes 0 but at least one dataset includes 0; grey hollow
    circle = pooled CI includes 0. Group labels of the metrics on the left.
    """
    from matplotlib.lines import Line2D

    _apply_style()
    _apply_times_font()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reg = load_regression_results(results_dir)
    if reg.is_empty():
        print('[WARN] No results found.')
        return []

    saved = []
    for case in stat_cases or ['raw']:
        df_case = reg.filter(pl.col('stat_case_parsed') == case)
        if metrics is not None:
            df_case = df_case.filter(pl.col('metric').is_in(metrics))
        pooled = df_case.filter(pl.col('regression_type') == 'pooled')
        within = df_case.filter(pl.col('regression_type') == 'within')
        if pooled.is_empty() or within.is_empty():
            print(f'[WARN] pooled and per-dataset results are both needed ({case}).')
            continue

        ypos, groups = _forest_layout(set(pooled['metric'].to_list()))

        analyses = [a for a in ANALYSIS_ORDER if a in set(pooled['analysis_type'])]
        fig, axes = plt.subplots(
            1,
            len(analyses),
            figsize=(3.8 * len(analyses), 8.5),
            sharey=True,
            gridspec_kw={'wspace': 0.12},
            squeeze=False,
        )
        axes = axes[0]
        for ax, cond in zip(axes, analyses):
            p_c = pooled.filter(pl.col('analysis_type') == cond)
            w_c = within.filter(pl.col('analysis_type') == cond)
            xmax, lows = 0.0, []
            for m, yy in ypos.items():
                row = p_c.filter(pl.col('metric') == m)
                if row.is_empty():
                    continue
                r = row.row(0, named=True)
                sd = r['control_std'] or 1.0
                b, lo, hi = r['beta'] / sd, r['ci_lower'] / sd, r['ci_upper'] / sd
                sig = np.sign(lo) == np.sign(hi)
                ds_rows = w_c.filter(pl.col('metric') == m)
                all_ds = ds_rows.height > 0 and all(
                    np.sign(x['ci_lower']) == np.sign(x['ci_upper'])
                    for x in ds_rows.iter_rows(named=True)
                )
                col = (FOREST_ALL if all_ds else FOREST_SOME) if sig else FOREST_NULL
                ax.plot(
                    [lo, hi],
                    [yy, yy],
                    color=col,
                    lw=2.4 if sig else 1.4,
                    zorder=2,
                    solid_capstyle='butt',
                )
                ax.plot(
                    b,
                    yy,
                    'D' if col == FOREST_SOME else 'o',
                    color=col,
                    ms=7.5,
                    mfc=col if sig else 'white',
                    mew=1.6,
                    zorder=3,
                )
                xmax = max(xmax, abs(lo), abs(hi))
                lows.append(lo)
            ax.axvline(0, color='#555555', lw=0.9, ls='--', zorder=1)
            ax.set_xlim(-xmax * 1.1 if min(lows) < 0 else -xmax * 0.05, xmax * 1.22)
            ax.set_title(
                f'{ANALYSIS_LABELS.get(cond, cond)}\n{int(p_c["n_pairs"].max())} pairs',
                fontsize=18,
            )
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x', color='#e6e6e6', lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis='x', labelsize=11)

        _forest_left_labels(axes[0], ypos, groups)
        fig.supxlabel(
            r'$\hat{\beta}\,/\,\sigma_{\mathrm{control}}$  '
            '(pooled over the datasets, 95% CI, model-union clustering)',
            fontsize=20,
            y=0.02,
        )
        handles = [
            Line2D(
                [],
                [],
                color=FOREST_ALL,
                marker='o',
                ls='-',
                lw=2.4,
                ms=7.5,
                label='Pooled CI excludes 0, all datasets exclude 0',
            ),
            Line2D(
                [],
                [],
                color=FOREST_SOME,
                marker='D',
                ls='-',
                lw=2.4,
                ms=7.5,
                label='Pooled CI excludes 0, at least one dataset includes 0',
            ),
            Line2D(
                [],
                [],
                color=FOREST_NULL,
                marker='o',
                ls='-',
                lw=1.4,
                ms=7.5,
                mfc='white',
                mew=1.6,
                label='Pooled CI includes 0',
            ),
        ]
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=3,
            frameon=False,
            fontsize=19,
            bbox_to_anchor=(0.5, -0.085),
            columnspacing=1.4,
        )
        path = output_dir / f'forest_pooled_{case}.pdf'
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
        print(f'  Saved: {path.name}')
    return saved


FOREST_DATASET_STYLE = {
    'cifar10': ('#477BFF', 'o'),
    'fashion_mnist': ('#E13D66', 's'),
    'mnist': ('#70D7D0', 'D'),
    'oxford-flowers': ('#F2A93B', '^'),
}


def plot_forest_datasets(
    results_dir: str | Path,
    output_dir: str | Path,
    stat_cases: list | None = None,
    metrics: list | None = None,
) -> list[Path]:
    """Forest plot with one estimate per dataset (no pooled estimate).

    Colour and marker identify the dataset; the marker is filled when the 95% CI
    excludes 0 and hollow when it includes 0. x = beta / control std.
    """
    from matplotlib.lines import Line2D

    _apply_style()
    _apply_times_font()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reg = load_regression_results(results_dir)
    if reg.is_empty():
        print('[WARN] No results found.')
        return []

    saved = []
    for case in stat_cases or ['raw']:
        within = reg.filter(
            (pl.col('stat_case_parsed') == case)
            & (pl.col('regression_type') == 'within')
        )
        if metrics is not None:
            within = within.filter(pl.col('metric').is_in(metrics))
        if within.is_empty():
            print(f'[WARN] No per-dataset results ({case}).')
            continue
        datasets = [d for d in FOREST_DATASET_STYLE if d in set(within['dataset'])]
        datasets += sorted(set(within['dataset']) - set(datasets))
        spacing = 1.8
        ypos, groups = _forest_layout(set(within['metric'].to_list()), spacing)
        analyses = [a for a in ANALYSIS_ORDER if a in set(within['analysis_type'])]
        step = 0.33
        offs = {d: (i - (len(datasets) - 1) / 2) * step for i, d in enumerate(datasets)}

        fig, axes = plt.subplots(
            1,
            len(analyses),
            figsize=(3.8 * len(analyses), 15),
            sharey=True,
            gridspec_kw={'wspace': 0.12},
            squeeze=False,
        )
        axes = axes[0]
        for ax, cond in zip(axes, analyses):
            w_c = within.filter(pl.col('analysis_type') == cond)
            xs = []
            for r in w_c.iter_rows(named=True):
                if r['metric'] not in ypos:
                    continue
                col, mk = FOREST_DATASET_STYLE.get(r['dataset'], ('#888888', 'o'))
                sd = r['control_std'] or 1.0
                b, lo, hi = r['beta'] / sd, r['ci_lower'] / sd, r['ci_upper'] / sd
                sig = np.sign(lo) == np.sign(hi)
                yy = ypos[r['metric']] + offs[r['dataset']]
                ax.plot(
                    [lo, hi],
                    [yy, yy],
                    color=col,
                    lw=2.0,
                    zorder=2,
                    solid_capstyle='butt',
                )
                ax.plot(
                    b,
                    yy,
                    mk,
                    color=col,
                    ms=6.5,
                    mfc=col if sig else 'white',
                    mew=1.5,
                    zorder=3,
                )
                xs += [lo, hi]
            xmax = max(abs(v) for v in xs)
            ax.axvline(0, color='#555555', lw=0.9, ls='--', zorder=1)
            ax.set_xlim(-xmax * 1.1 if min(xs) < 0 else -xmax * 0.05, xmax * 1.22)
            ax.set_title(ANALYSIS_LABELS.get(cond, cond), fontsize=18)
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x', color='#e6e6e6', lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis='x', labelsize=11)

        _forest_left_labels(axes[0], ypos, groups, spacing, group_fontsize=16)
        fig.subplots_adjust(bottom=0.065)  # the figure is tall: keep the x label close
        fig.supxlabel(
            r'$\hat{\beta}\,/\,\sigma_{\mathrm{control}}$  '
            '(per dataset, 95% CI, model-union clustering)',
            fontsize=20,
            y=0.005,
        )
        handles = [
            Line2D(
                [],
                [],
                color=FOREST_DATASET_STYLE.get(d, ('#888888', 'o'))[0],
                marker=FOREST_DATASET_STYLE.get(d, ('#888888', 'o'))[1],
                ls='-',
                lw=2.0,
                ms=7.5,
                label=DATASET_LABELS.get(d, d),
            )
            for d in datasets
        ]
        key = [
            Line2D(
                [],
                [],
                color='#444444',
                marker='o',
                ls='',
                ms=7.5,
                label='Filled: CI excludes 0',
            ),
            Line2D(
                [],
                [],
                color='#444444',
                marker='o',
                ls='',
                ms=7.5,
                mfc='white',
                mew=1.5,
                label='Hollow: CI includes 0',
            ),
        ]
        # Two legends inside the figure width: datasets on the left, fill key on the
        # right. The key has no line, so its handle box is short to keep text close.
        # Align the legends with the plot: from the left end of the group labels to the
        # right edge of the last panel.
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        x_left = inv.transform(
            (axes[0].get_tightbbox(fig.canvas.get_renderer()).x0, 0)
        )[0]
        x_right = axes[-1].get_position().x1
        leg1 = fig.legend(
            handles=handles,
            loc='lower left',
            ncol=len(handles),
            frameon=False,
            fontsize=18,
            bbox_to_anchor=(x_left, -0.05),
            columnspacing=1.4,
            borderaxespad=0,
        )
        fig.add_artist(leg1)
        fig.legend(
            handles=key,
            loc='lower right',
            ncol=2,
            frameon=False,
            fontsize=18,
            bbox_to_anchor=(x_right, -0.05),
            columnspacing=1.4,
            handlelength=0.8,
            handletextpad=0.4,
            borderaxespad=0,
        )
        path = output_dir / f'forest_datasets_{case}.pdf'
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
        print(f'  Saved: {path.name}')
    return saved


# ---------------------------------------------------------------------------
# Figure 2 — Faceted Group Means
# ---------------------------------------------------------------------------


def plot_group_means(
    df: pl.DataFrame,
    metric: str,
    stat_case: str,
    analysis_type: str,
    output_dir: str | Path,
) -> Path:
    """Control vs treatment means per architecture, faceted by arch_key and dataset.

    Parameters
    ----------
    df : raw per-model DataFrame (from the source parquet)
    metric : one of the 14 geometric metrics
    stat_case : 'raw', 'proto_no_prewhiten', or 'proto_prewhiten'
    analysis_type : one of the 4 analysis types
    output_dir : path to save the figure

    Returns
    -------
    Path to saved figure.
    """
    _apply_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset = df.filter(
        (pl.col('stat_case') == stat_case) & (pl.col('analysis_type') == analysis_type)
    ).to_pandas()

    subset['group'] = subset['is_treatment'].map({0: 'Control', 1: 'Treatment'})

    has_dataset = 'dataset' in subset.columns

    archs = sorted(subset['arch_key'].unique())
    n_archs = len(archs)
    ncols = min(6, n_archs)
    nrows = int(np.ceil(n_archs / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3 * ncols, 3 * nrows),
        sharey=True,
    )
    if nrows * ncols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    datasets = sorted(subset['dataset'].unique()) if has_dataset else [None]
    palette = {'Control': '#7ea6c9', 'Treatment': ACCENT_COLOR}
    if has_dataset and len(datasets) > 1:
        dataset_palette = {
            ds: sns.color_palette('tab10')[i] for i, ds in enumerate(datasets)
        }

    for i, arch in enumerate(archs):
        ax = axes[i]
        arch_data = subset[subset['arch_key'] == arch]
        hue = 'dataset' if has_dataset and len(datasets) > 1 else 'group'
        sns.pointplot(
            data=arch_data,
            x='group',
            y=metric,
            hue=hue,
            palette=dataset_palette if hue == 'dataset' else palette,
            dodge=False,
            errorbar=('ci', 95),
            capsize=0.15,
            ax=ax,
            legend=False,
        )
        ax.set_title(_tex(arch), fontsize=7, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(labelsize=7)

    for j in range(n_archs, len(axes)):
        axes[j].set_visible(False)

    metric_label = METRIC_LABELS.get(metric, metric)
    case_label = STAT_CASE_LABELS.get(stat_case, stat_case)
    analysis_label = ANALYSIS_LABELS.get(analysis_type, analysis_type)
    fig.suptitle(
        f'{metric_label} — {analysis_label}\n{case_label}',
        fontsize=12,
        fontweight='bold',
    )
    fig.supylabel(metric_label, fontsize=10)
    fig.tight_layout()

    path = output_dir / f'group_means__{metric}__{stat_case}__{analysis_type}.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')
    return path


# ---------------------------------------------------------------------------
# Figure 3 — Partial Regression (Added Variable) Plot
# ---------------------------------------------------------------------------


def plot_partial_regression(
    df: pl.DataFrame,
    metric: str,
    stat_case: str,
    analysis_type: str,
    output_dir: str | Path,
    extra_formula: str = '',
    regression_type: str | None = None,
) -> Path:
    """Partial regression plot for the treatment effect after removing covariates.

    Parameters
    ----------
    df : raw per-model DataFrame
    metric : outcome variable
    stat_case : representation space
    analysis_type : comparison type
    output_dir : path to save the figure
    extra_formula : extra RHS terms for the regression formula
        (e.g., ' + C(dataset) + C(arch_key)' for pooled)
    regression_type : label for the title (e.g., 'pooled', 'within')

    Returns
    -------
    Path to saved figure.
    """
    _apply_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset = df.filter(
        (pl.col('stat_case') == stat_case) & (pl.col('analysis_type') == analysis_type)
    ).to_pandas()

    model_full = _fit_ols(subset, metric, extra_formula=extra_formula)

    covariate_terms = extra_formula.strip().lstrip('+').strip()
    y_on_covars = smf.ols(f'{metric} ~ {covariate_terms}', data=subset).fit()
    resid_y = y_on_covars.resid

    # Residualize treatment on covariates
    x_on_covars = smf.ols(f'is_treatment ~ {covariate_terms}', data=subset).fit()
    resid_x = x_on_covars.resid

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        resid_x,
        resid_y,
        c=ACCENT_COLOR,
        alpha=0.5,
        s=20,
        edgecolors='white',
        linewidths=0.3,
        zorder=2,
    )

    slope = model_full.params.get('is_treatment', 0)
    x_range = np.array([resid_x.min(), resid_x.max()])
    ax.plot(x_range, slope * x_range, color='black', linewidth=1.2, zorder=3)
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)
    ax.axvline(0, color='black', linewidth=0.5, linestyle='--', alpha=0.3)

    metric_label = METRIC_LABELS.get(metric, metric)
    case_label = STAT_CASE_LABELS.get(stat_case, stat_case)
    analysis_label = ANALYSIS_LABELS.get(analysis_type, analysis_type)
    rt_label = f' ({regression_type})' if regression_type else ''
    title = f'Partial Regression — {metric_label}\n{analysis_label}{rt_label}'
    title = f'{title} | {case_label}'
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel(r'is\_treatment $|$ covariates', fontsize=10)
    ax.set_ylabel(f'{metric_label} $|$ covariates', fontsize=10)

    fig.tight_layout()
    tag = f'__{regression_type}' if regression_type else ''
    path = output_dir / f'partial_reg__{metric}__{stat_case}__{analysis_type}{tag}.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')
    return path


# ---------------------------------------------------------------------------
# Figure 4 — Residual Diagnostics
# ---------------------------------------------------------------------------


def plot_residual_diagnostics(
    df: pl.DataFrame,
    metric: str,
    stat_case: str,
    analysis_type: str,
    output_dir: str | Path,
    extra_formula: str = '',
    regression_type: str | None = None,
) -> Path:
    """Residual diagnostics: (a) residuals vs fitted, (b) residuals by arch_key.

    Parameters
    ----------
    df : raw per-model DataFrame
    metric : outcome variable
    stat_case : representation space
    analysis_type : comparison type
    output_dir : path to save the figure
    extra_formula : extra RHS terms for the regression formula
    regression_type : label for the title (e.g., 'pooled', 'within')

    Returns
    -------
    Path to saved figure.
    """
    _apply_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subset = df.filter(
        (pl.col('stat_case') == stat_case) & (pl.col('analysis_type') == analysis_type)
    ).to_pandas()

    model = _fit_ols(subset, metric, extra_formula=extra_formula)
    residuals = model.resid
    fitted = model.fittedvalues

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.scatter(
        fitted,
        residuals,
        c=ACCENT_COLOR,
        alpha=0.4,
        s=20,
        edgecolors='white',
        linewidths=0.3,
    )
    ax1.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax1.set_xlabel('Fitted Values', fontsize=10)
    ax1.set_ylabel('Residuals', fontsize=10)
    ax1.set_title('(a) Residuals vs Fitted', fontsize=11, fontweight='bold')

    subset_resid = subset.copy()
    subset_resid['residual'] = residuals.values

    arch_var = (
        subset_resid.groupby('arch_key')['residual'].std().sort_values(ascending=False)
    )
    arch_order = arch_var.index.tolist()

    if len(arch_order) > 20:
        top_archs = arch_order[:20]
        subset_resid = subset_resid[subset_resid['arch_key'].isin(top_archs)]
        arch_order = top_archs
        ax2.set_title(
            '(b) Residuals by Architecture (top 20 by std)',
            fontsize=11,
            fontweight='bold',
        )
    else:
        ax2.set_title(
            '(b) Residuals by Architecture',
            fontsize=11,
            fontweight='bold',
        )

    sns.boxplot(
        data=subset_resid,
        x='arch_key',
        y='residual',
        order=arch_order,
        color='#7ea6c9',
        fliersize=2,
        linewidth=0.7,
        ax=ax2,
    )
    ax2.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax2.set_xlabel('Architecture', fontsize=10)
    ax2.set_ylabel('Residuals', fontsize=10)
    ax2.tick_params(axis='x', rotation=90, labelsize=6)

    ticks = ax2.get_xticks()
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([_tex(lbl.get_text()) for lbl in ax2.get_xticklabels()])

    threshold = arch_var.median() + 1.5 * arch_var.std()
    high_var = arch_var[arch_var > threshold].index.tolist()
    for label in ax2.get_xticklabels():
        raw_name = label.get_text().replace(r'\_', '_')
        if raw_name in high_var:
            label.set_color(ACCENT_COLOR)
            label.set_fontweight('bold')

    metric_label = METRIC_LABELS.get(metric, metric)
    case_label = STAT_CASE_LABELS.get(stat_case, stat_case)
    analysis_label = ANALYSIS_LABELS.get(analysis_type, analysis_type)
    rt_label = f' ({regression_type})' if regression_type else ''
    title = f'Residual Diagnostics — {metric_label}\n{analysis_label}{rt_label}'
    title = f'{title} | {case_label}'
    fig.suptitle(title, fontsize=12, fontweight='bold')

    fig.tight_layout()
    tag = f'__{regression_type}' if regression_type else ''
    path = output_dir / f'residuals__{metric}__{stat_case}__{analysis_type}{tag}.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')
    return path

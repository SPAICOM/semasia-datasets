"""Statistical analysis of the pretraining conditions (minimal version).

Each condition is a set of matched pairs (control model, treatment model) built by
``build_pairs``. For every metric and dataset the effect of the condition is the mean
of the paired differences

    d_{p,s} = metric(treatment_p, s) - metric(control_p, s),     beta_s = mean_p
    d_{p,s}.

The pooled effect averages, for each pair, the differences over the datasets and then
over the pairs. Because a model appears in many pairs, the standard error is
dyadic-robust (clustered on the union of control and treatment model ids) and the 95% CI
is a t interval with G - 1 degrees of freedom, G = number of distinct models (see
``src/stats/inference.py``). There is no covariate: the ceteris-paribus comparison is
given by the construction of the pairs. No multiple-testing correction, bootstrap or
robust/sample-sensitive classification.

Config keys beyond the yaml (pass with +key=value): registry_path (local parquet instead
of the Hub),
metrics_dir (default results/compute_metrics), results_dir (default results/stat),
same_pretrain_tasks (default true), same_paradigm (default true), density_log10 (default
true). pretrain_dataset is compared as a
set of corpora and pretrain_ft as an ordered sequence (see build_pairs).

Usage:
    uv run scripts/stat_analysis.py

Output (results_dir):
    - combined.parquet: raw per-model data with dataset column
    - stat__{metric}__raw___pooled.parquet: pooled effect per condition
        (beta, se, ci_lower, ci_upper, p_value, n_pairs, n_models, control_std)
    - stat__{metric}__raw__{dataset}.parquet: effect per dataset (same columns)
    - latex_table___pooled.tex, obs_table.tex
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import numpy as np
import polars as pl
from omegaconf import DictConfig

from src.stats.inference import dyadic_mean, pair_frame

logging.getLogger('httpx').setLevel(logging.WARNING)

DATASET_SPLITS = {
    'cifar10': {'train', 'test'},
    'cifar100': {'train', 'test'},
    'mnist': {'train', 'test'},
    'fashion_mnist': {'train', 'test'},
    'imagenet-1k': {'validation', 'test'},
    'tiny-imagenet': {'train'},
    'celeba': {'train', 'test'},
    'svhn': {'train', 'test'},
}

IMAGENET_VARIANTS = [
    'ImageNet-1K',
    'ImageNet-12K',
    'ImageNet-21K',
    'ImageNet-Winter-21K',
    'ImageNet-22K',
]

IMAGENET_DIFFICULTY = {ds: i for i, ds in enumerate(IMAGENET_VARIANTS)}

VIT_SIZE_ORDER = {
    'tiny': 0,
    'small': 1,
    'base': 2,
    'medium': 3,
    'large': 4,
    'huge': 5,
    'gigantic': 6,
    'enormous': 7,
}

SIZE_ORDER = {
    'xxsmall': 0,
    'xsmall': 1,
    'tiny': 2,
    'small': 3,
    'base': 4,
    'medium': 5,
    'large': 6,
    'xlarge': 7,
    'huge': 8,
    'gigantic': 9,
    'enormous': 10,
}

FAMILY_SIZE_ORDERS = {
    'ViT': {
        'tiny': 0,
        'small': 1,
        'base': 2,
        'medium': 3,
        'large': 4,
        'huge': 5,
        'gigantic': 6,
        'enormous': 7,
    },
    'ConvNeXt': {
        'tiny': 4,
        'small': 5,
        'base': 6,
        'large': 7,
        'xlarge': 8,
        'huge': 9,
    },
    'Swin': {'tiny': 0, 'small': 1, 'base': 2, 'large': 3},
    'DeiT': {'tiny': 0, 'small': 1, 'base': 2, 'medium': 3, 'large': 4, 'huge': 5},
    'MaxViT': {'tiny': 0, 'small': 1, 'base': 2, 'large': 3, 'xlarge': 4},
    'MobileNet': {
        'small': 3,
        'medium': 4,
        'large': 5,
    },
    'MobileViT': {
        'xxsmall': 0,
        'xsmall': 1,
        'small': 2,
        'medium': 3,
        'large': 4,
        'xlarge': 5,
    },
}


@hydra.main(
    config_path='../configs/hydra/',
    config_name='stat_analysis',
    version_base='1.3',
)
def main(cfg: DictConfig) -> None:
    current: Path = Path('.')
    results_dir: Path = current / cfg.get('results_dir', 'results/stat')
    metrics_dir: Path = current / cfg.get('metrics_dir', 'results/compute_metrics')
    results_dir.mkdir(parents=True, exist_ok=True)

    split = cfg.split

    # Normalise datasets to list (backward compat for string / single-item configs)
    raw_datasets = cfg.get('datasets', [])
    datasets = [raw_datasets] if isinstance(raw_datasets, str) else list(raw_datasets)

    for ds in datasets:
        valid_splits = DATASET_SPLITS.get(ds, {'train'})
        if split not in valid_splits:
            raise ValueError(f'Invalid split {split!r} for dataset {ds!r}.')

    print('\n[INFO] Loading model registry...')
    model_df = pl.read_parquet(
        cfg.get(
            'registry_path',
            'hf://datasets/spaicom-lab/semasia-model-registry/**/*.parquet',
        )
    )
    model_df = model_df.with_columns(
        pl.col('model_name').str.split('.').list.first().alias('arch_key')
    )

    pairs_df = build_pairs(model_df)
    # Matching condition: control and treatment share the same set of pretrain_tasks
    # (config key same_pretrain_tasks, default true; false gives the pairs without this
    # condition).
    if cfg.get('same_pretrain_tasks', True):
        tasks = model_df.select('model_name', 'pretrain_tasks')
        pairs_df = (
            pairs_df.join(
                tasks.rename({'model_name': 'control_model', 'pretrain_tasks': '_tc'}),
                on='control_model',
            )
            .join(
                tasks.rename(
                    {'model_name': 'treatment_model', 'pretrain_tasks': '_tt'}
                ),
                on='treatment_model',
            )
            .filter(
                pl.col('_tc').list.sort().list.join('|')
                == pl.col('_tt').list.sort().list.join('|')
            )
            .drop('_tc', '_tt')
        )
    # Matching condition: control and treatment share the same learning paradigm
    # (config key same_paradigm, default true; explicit, not only implied by
    # pretrain_tasks).
    if cfg.get('same_paradigm', True):
        paradigm = model_df.select('model_name', 'paradigm')
        pairs_df = (
            pairs_df.join(
                paradigm.rename({'model_name': 'control_model', 'paradigm': '_pc'}),
                on='control_model',
            )
            .join(
                paradigm.rename({'model_name': 'treatment_model', 'paradigm': '_pt'}),
                on='treatment_model',
            )
            .filter(pl.col('_pc') == pl.col('_pt'))
            .drop('_pc', '_pt')
        )
    # Attach architecture family from the registry using the control model.
    pairs_df = pairs_df.join(
        model_df.select(['model_name', 'family']).rename(
            {'model_name': 'control_model'}
        ),
        on='control_model',
        how='left',
    ).sort(['analysis_type', 'control_model', 'treatment_model'])  # reproducible order
    print(f'  Total pairs: {len(pairs_df)}')
    for at in pairs_df['analysis_type'].unique().to_list():
        count = len(pairs_df.filter(pl.col('analysis_type') == at))
        print(f'    {at}: {count}')

    print('\n[INFO] Loading precomputed metrics...')
    all_metrics = []
    for ds in datasets:
        metrics_path = (
            metrics_dir / f'{cfg.repo_id}__{cfg.prefix}{ds}__{split}_stat.parquet'
        )
        if not metrics_path.exists():
            print(f'  [WARN] Metrics not found for {ds}: {metrics_path}')
            continue
        m_df = pl.read_parquet(metrics_path).with_columns(pl.lit(ds).alias('dataset'))
        print(f'  Loaded {len(m_df)} rows from {ds}')

        if cfg.get('compute_probing', False):
            probing_path = (
                metrics_dir
                / f'{cfg.repo_id}__{cfg.prefix}{ds}__{split}_probing.parquet'
            )
            if probing_path.exists():
                probing_df = pl.read_parquet(probing_path)
                probing_metrics = probing_df.select(
                    [
                        'model',
                        'probing_accuracy',
                        'probing_recall',
                        'probing_precision',
                        'probing_f1',
                    ]
                )
                m_df = m_df.join(probing_metrics, on='model', how='left')

        all_metrics.append(m_df)

    if not all_metrics:
        print('[ERROR] No metrics loaded.')
        return

    metrics_df = pl.concat(all_metrics)
    print(f'  Total metric rows: {len(metrics_df)}')
    print(f'  Available models: {metrics_df["model"].n_unique()}')

    print('\n[INFO] Building results from pairs...')
    all_results = []
    missing_models = set()

    for ds in datasets:
        ds_metrics = metrics_df.filter(pl.col('dataset') == ds)
        available_ds_models = set(ds_metrics['model'].unique().to_list())

        for row in pairs_df.iter_rows(named=True):
            analysis_type = row['analysis_type']
            control_model = row['control_model']
            treatment_model = row['treatment_model']
            arch_key = row['arch_key']
            arch_family = row.get('family') or arch_key

            if control_model not in available_ds_models:
                missing_models.add(control_model)
                continue
            if treatment_model not in available_ds_models:
                missing_models.add(treatment_model)
                continue

            control_metrics = ds_metrics.filter(pl.col('model') == control_model)
            treatment_metrics = ds_metrics.filter(pl.col('model') == treatment_model)

            for stat_case in ['raw']:
                control_case = control_metrics.filter(pl.col('stat_case') == stat_case)
                treatment_case = treatment_metrics.filter(
                    pl.col('stat_case') == stat_case
                )

                if len(control_case) == 0 or len(treatment_case) == 0:
                    continue

                metric_cols = [
                    c
                    for c in control_case.columns
                    if c
                    not in [
                        'arch_key',
                        'stat_case',
                        'n_prototypes',
                        'prewhiten',
                        'model',
                        'split',
                        'dataset',
                    ]
                ]
                control_row = control_case.to_dicts()[0]
                treatment_row = treatment_case.to_dicts()[0]

                all_results.append(
                    {
                        'analysis_type': analysis_type,
                        'arch_key': arch_key,
                        'arch_family': arch_family,
                        'dataset': ds,
                        'model_name': control_model,
                        'is_treatment': 0,
                        'stat_case': stat_case,
                        **{k: control_row[k] for k in metric_cols},
                    }
                )

                all_results.append(
                    {
                        'analysis_type': analysis_type,
                        'arch_key': arch_key,
                        'arch_family': arch_family,
                        'dataset': ds,
                        'model_name': treatment_model,
                        'is_treatment': 1,
                        'stat_case': stat_case,
                        **{k: treatment_row[k] for k in metric_cols},
                    }
                )

    if missing_models:
        print(f'\n[WARN] Missing models ({len(missing_models)}):')
        for m in sorted(missing_models)[:10]:
            print(f'  - {m}')
        if len(missing_models) > 10:
            print(f'  ... and {len(missing_models) - 10} more')

    if not all_results:
        print('\n[ERROR] No results to save.')
        return

    df = pl.DataFrame(all_results)
    # Density is heavy-tailed: analysed on the log10 scale (config key density_log10,
    # default true; false keeps the raw scale).
    if cfg.get('density_log10', True):
        df = df.with_columns(pl.col('density').log10())

    null_counts = {c: df[c].null_count() for c in df.columns if df[c].null_count() > 0}
    if null_counts:
        print('\n[WARN] Null values found in combined DataFrame:')
        for col, count in null_counts.items():
            print(f'  {col}: {count} nulls ({100 * count / len(df):.1f}%)')
    else:
        print('\n[OK] No null values in combined DataFrame.')

    output_path = results_dir / 'combined.parquet'
    df.write_parquet(output_path)
    print(f'\n[Saved] {len(df)} results to {output_path}')

    print('\n[RESULTS] DataFrame preview:')
    print(df.head(10))

    outcomes = cfg.get('metrics', ['effective_rank_fast', 'participation_ratio_fast'])
    if cfg.get('compute_probing', False):
        probing_outcomes = cfg.get(
            'probing_outcomes',
            [
                'probing_accuracy',
                'probing_recall',
                'probing_precision',
                'probing_f1',
            ],
        )
        outcomes.extend(probing_outcomes)
    run_stat_analysis(df, results_dir, outcomes)
    write_latex_table(results_dir, outcomes)
    write_obs_table(df, results_dir)


def build_pairs(model_df: pl.DataFrame) -> pl.DataFrame:
    """Build all analysis pairs with correct constraints.

    1. dataset_change: same (arch_key, aug), both no ft, different ds
       control = easier dataset, treatment = harder dataset
    2. large_vs_finetuned (Specialization): same (arch_key, pretrain_dataset,
       aug), pretrained on a larger ImageNet variant than IN-1K
       control = no finetuning, treatment = same checkpoint finetuned to IN-1K
    3. small_vs_finetuned (Transfer Learning): same (arch_key, aug)
       control = trained directly on IN-1K (no ft),
       treatment = pretrained on a larger variant, then finetuned to IN-1K
    4. augmentation: same (arch_key, pretrain_dataset, full ft chain), with/without aug
       control = with augmentation, treatment = no augmentation
    5. model_scale: same (pretrain_dataset, aug, ft), vit family only
       control = smaller model, treatment = larger model

    Only considers ImageNet variants as pretrain datasets.
    pretrain_dataset (a list) is compared as a SET of corpora via '_ds_key'; pretrain_ft
    (a list) as a SEQUENCE via '_ft_key'.
    """
    rows = []

    # pretrain_ft is an ORDERED LIST of fine-tuning datasets (null / empty = no
    # fine-tuning).
    # '_ft_key' = the whole chain as a string, used where the same fine-tuning is
    # required.
    model_df = model_df.with_columns(
        pl.when(pl.col('pretrain_ft').list.len() > 0)
        .then(pl.col('pretrain_ft').list.join(' > '))
        .otherwise(None)
        .alias('_ft_key')
    )
    # pretrain_dataset is a LIST of pretraining corpora, treated as a SET: '_ds_key' =
    # the sorted elements joined
    # (the order of the pretraining corpora has no meaning; pretrain_ft, in contrast, is
    # a SEQUENCE: '_ft_key' keeps its order).
    model_df = model_df.with_columns(
        pl.col('pretrain_dataset').list.sort().list.join(' + ').alias('_ds_key')
    )

    # ImageNet variants only: every corpus of the pretraining is an ImageNet variant
    imagenet_df = model_df.filter(
        pl.col('pretrain_dataset')
        .list.eval(pl.element().is_in(IMAGENET_VARIANTS))
        .list.all()
    )

    no_ft = imagenet_df.filter(pl.col('_ft_key').is_null())
    # Fine-tuned treatments of Specialization / Transfer Learning must come from a
    # pretraining on a
    # LARGER ImageNet variant than IN-1K (IN-12K / 21K / 22K ...) and be fine-tuned to
    # IN-1K
    # (IN-1K in the fine-tuning chain); IN-1K -> IN-1K models are excluded.
    ft_to_1k = imagenet_df.filter(
        pl.col('pretrain_ft').list.contains('ImageNet-1K')
        & (pl.col('_ds_key') != 'ImageNet-1K')
    )

    # 1. DATASET CHANGE: same (arch_key, aug), both no ft, different ds
    #    treatment = smaller/easier dataset, control = larger/harder dataset
    for aug_val in [None] + imagenet_df.filter(pl.col('pretrain_aug').is_not_null())[
        'pretrain_aug'
    ].unique().to_list():
        if aug_val is None:
            aug_no_ft = no_ft.filter(pl.col('pretrain_aug').is_null())
        else:
            aug_no_ft = no_ft.filter(pl.col('pretrain_aug') == aug_val)

        arch_datasets = aug_no_ft.group_by('arch_key').agg(
            pl.col('model_name').alias('models'),
            pl.col('_ds_key').alias('datasets'),
        )

        for row in arch_datasets.iter_rows(named=True):
            arch_key = row['arch_key']
            models = row['models']
            datasets = row['datasets']

            sorted_pairs = []
            for i, (m1, d1) in enumerate(zip(models, datasets)):
                for m2, d2 in zip(models[i + 1 :], datasets[i + 1 :]):
                    if d1 == d2:
                        continue
                    diff1 = IMAGENET_DIFFICULTY.get(d1, 999)
                    diff2 = IMAGENET_DIFFICULTY.get(d2, 999)
                    if diff1 < diff2:
                        sorted_pairs.append((m1, d1, m2, d2))
                    else:
                        sorted_pairs.append((m2, d2, m1, d1))

            for easier_model, easier_ds, harder_model, harder_ds in sorted_pairs:
                rows.append(
                    {
                        'analysis_type': 'dataset_change',
                        'control_model': easier_model,
                        'treatment_model': harder_model,
                        'arch_key': arch_key,
                    }
                )

    # 2. FINETUNING_LARGE: same (arch_key, pretrain_dataset, aug), with/without ft
    for aug_val in [None] + imagenet_df.filter(pl.col('pretrain_aug').is_not_null())[
        'pretrain_aug'
    ].unique().to_list():
        if aug_val is None:
            no_ft_filtered = no_ft.filter(pl.col('pretrain_aug').is_null())
            ft_filtered = ft_to_1k.filter(pl.col('pretrain_aug').is_null())
        else:
            no_ft_filtered = no_ft.filter(pl.col('pretrain_aug') == aug_val)
            ft_filtered = ft_to_1k.filter(pl.col('pretrain_aug') == aug_val)

        pairs_all = ft_filtered.select(['arch_key', 'model_name', '_ds_key']).join(
            no_ft_filtered.select(['arch_key', 'model_name', '_ds_key']),
            on=['arch_key', '_ds_key'],
            suffix='_ctrl',
        )

        pairs = pairs_all.filter(pl.col('_ds_key').is_not_null())

        rows.extend(
            [
                {
                    'analysis_type': 'large_vs_finetuned',
                    'control_model': row['model_name_ctrl'],
                    'treatment_model': row['model_name'],
                    'arch_key': row['arch_key'],
                }
                for row in pairs.iter_rows(named=True)
            ]
        )

    # 3. TRANSFER LEARNING (small_vs_finetuned):
    #    control=large->ft->1K, treatment=in1k no ft
    in1k_no_ft = imagenet_df.filter(
        (pl.col('_ds_key') == 'ImageNet-1K') & pl.col('_ft_key').is_null()
    )

    for aug_val in [None] + imagenet_df.filter(pl.col('pretrain_aug').is_not_null())[
        'pretrain_aug'
    ].unique().to_list():
        if aug_val is None:
            in1k_no_ft_aug = in1k_no_ft.filter(pl.col('pretrain_aug').is_null())
            ft_to_1k_aug = ft_to_1k.filter(pl.col('pretrain_aug').is_null())
        else:
            in1k_no_ft_aug = in1k_no_ft.filter(pl.col('pretrain_aug') == aug_val)
            ft_to_1k_aug = ft_to_1k.filter(pl.col('pretrain_aug') == aug_val)

        pairs = ft_to_1k_aug.select(['arch_key', 'model_name']).join(
            in1k_no_ft_aug.select(['arch_key', 'model_name']),
            on='arch_key',
            suffix='_ctrl',
        )

        rows.extend(
            [
                {
                    'analysis_type': 'small_vs_finetuned',
                    'control_model': row['model_name_ctrl'],
                    'treatment_model': row['model_name'],
                    'arch_key': row['arch_key'],
                }
                for row in pairs.iter_rows(named=True)
            ]
        )

    # 4. AUGMENTATION: control=no aug, treatment=with aug
    all_with_aug = imagenet_df.filter(pl.col('pretrain_aug').is_not_null())
    aug_combos = all_with_aug.group_by(['arch_key', '_ds_key', '_ft_key']).agg(
        pl.col('model_name').alias('aug_models'),
    )
    no_aug_models = imagenet_df.filter(pl.col('pretrain_aug').is_null())

    for row in aug_combos.iter_rows(named=True):
        arch_key = row['arch_key']
        pretrain_ds = row['_ds_key']
        pretrain_ft_val = row['_ft_key']

        if pretrain_ds is None:
            if pretrain_ft_val is None:
                no_aug_matches = no_aug_models.filter(
                    (pl.col('arch_key') == arch_key)
                    & (pl.col('_ds_key').is_null())
                    & (pl.col('_ft_key').is_null())
                )['model_name'].to_list()
            else:
                no_aug_matches = no_aug_models.filter(
                    (pl.col('arch_key') == arch_key)
                    & (pl.col('_ds_key').is_null())
                    & (pl.col('_ft_key') == pretrain_ft_val)
                )['model_name'].to_list()
        else:
            if pretrain_ft_val is None:
                no_aug_matches = no_aug_models.filter(
                    (pl.col('arch_key') == arch_key)
                    & (pl.col('_ds_key') == pretrain_ds)
                    & (pl.col('_ft_key').is_null())
                )['model_name'].to_list()
            else:
                no_aug_matches = no_aug_models.filter(
                    (pl.col('arch_key') == arch_key)
                    & (pl.col('_ds_key') == pretrain_ds)
                    & (pl.col('_ft_key') == pretrain_ft_val)
                )['model_name'].to_list()

        for aug_model, no_aug_model in [
            (a, n) for a in row['aug_models'] for n in no_aug_matches
        ]:
            rows.append(
                {
                    'analysis_type': 'augmentation',
                    'control_model': no_aug_model,
                    'treatment_model': aug_model,
                    'arch_key': arch_key,
                }
            )

    # 5. MODEL SCALE: same (pretrain_dataset, aug, ft), vit family only
    #    control = smaller model, treatment = larger model
    rows.extend(_build_model_scale_pairs(imagenet_df))

    return pl.DataFrame(rows)


def _build_model_scale_pairs(imagenet_df: pl.DataFrame) -> list[dict]:
    """Build model scale pairs for multiple architecture families.

    For each family in FAMILY_SIZE_ORDERS:
        1. Filter to that family
        2. Group by (pretrain_dataset, pretrain_aug, pretrain_ft)
        3. Order by size (primary), num_parameters (secondary)
        4. Create pairs: smaller = control, larger = treatment

    arch_key is set to lowercase family name for regression control.
    """
    rows = []

    for family, family_order in FAMILY_SIZE_ORDERS.items():
        # Filter to one family first (ensures consistent group definitions)
        family_df = imagenet_df.filter(pl.col('family') == family)

        if len(family_df) == 0:
            continue

        group_cols = [
            '_ds_key',
            'pretrain_aug',
            '_ft_key',
        ]  # _ds_key: set of pretraining corpora (see build_pairs)
        grouped = family_df.group_by(group_cols).agg(
            pl.col('model_name').alias('models'),
            pl.col('size').alias('sizes'),
            pl.col('num_parameters').alias('params'),
        )

        for row in grouped.iter_rows(named=True):
            models = row['models']
            sizes = row['sizes']
            params = row['params']

            valid_indices = []
            for i in range(len(models)):
                size_val = sizes[i].lower() if sizes[i] is not None else None

                if size_val not in family_order:
                    continue

                size_idx = family_order[size_val]
                param_val = params[i] if params[i] is not None else 0
                valid_indices.append((i, size_idx, param_val))

            valid_indices.sort(key=lambda x: (x[1], x[2]))

            for i in range(len(valid_indices)):
                idx1 = valid_indices[i][0]
                for j in range(i + 1, len(valid_indices)):
                    idx2 = valid_indices[j][0]
                    smaller_model = models[idx1]
                    larger_model = models[idx2]
                    rows.append(
                        {
                            'analysis_type': 'model_scale',
                            'control_model': smaller_model,
                            'treatment_model': larger_model,
                            'arch_key': family.lower(),
                        }
                    )

    return rows


def run_stat_analysis(
    metrics_df: pl.DataFrame, results_dir: Path, outcomes: list[str]
) -> None:
    """Paired-difference effects (per dataset and pooled) with dyadic standard errors.

    ``metrics_df`` is the long frame of ``main`` (rows ordered as control, treatment).
    A control-group standard deviation per metric (across conditions and datasets) is
    saved with the results so the plot can rescale beta across metrics.
    """
    df = metrics_df.filter(pl.col('stat_case') == 'raw')
    present = [o for o in outcomes if o in df.columns]
    if df.select(present).null_count().sum_horizontal().item() > 0:
        raise ValueError('null metric values: the analysis needs complete pairs')
    control_std = {
        o: float(df.filter(pl.col('is_treatment') == 0)[o].std()) for o in present
    }
    pairs = pair_frame(df, present)
    datasets = sorted(pairs['dataset'].unique().to_list())

    for outcome in present:
        d = pairs.with_columns((pl.col(f'{outcome}__trt') - pl.col(outcome)).alias('d'))
        tables: dict[str, list[dict]] = {'pooled': [], **{ds: [] for ds in datasets}}
        for cond in pairs['analysis_type'].unique(maintain_order=True):
            sub = d.filter(pl.col('analysis_type') == cond)
            if len(sub) < 2:
                continue
            # per dataset
            for ds in datasets:
                s = sub.filter(pl.col('dataset') == ds)
                if len(s) >= 2:
                    tables[ds].append(_effect_row(s, cond, outcome, control_std, ds))
            # pooled: mean over the datasets of the pair-level difference
            pooled = sub.group_by(['ctrl_model', 'trt_model']).agg(pl.col('d').mean())
            tables['pooled'].append(
                _effect_row(pooled, cond, outcome, control_std, None)
            )
        for name, rows in tables.items():
            if not rows:
                continue
            tag = '___pooled' if name == 'pooled' else f'__{name}'
            path = results_dir / f'stat__{outcome}__raw{tag}.parquet'
            pl.DataFrame(rows).write_parquet(path)
            print(f'  Saved: {path.name}')
    print(f'\n[COMPLETE] Results saved to {results_dir}')


def _effect_row(
    s: pl.DataFrame, cond: str, outcome: str, control_std: dict, dataset: str | None
) -> dict:
    est = dyadic_mean(
        s['d'].to_numpy(), s['ctrl_model'].to_numpy(), s['trt_model'].to_numpy()
    )
    return {
        'analysis_type': cond,
        'stat_case': 'raw',
        'outcome': outcome,
        'regression_type': 'pooled' if dataset is None else 'within',
        **est,
        'control_std': control_std[outcome],
        'term': 'mean_paired_difference',
        'inference': 'dyadic_t',
        **({'dataset': dataset} if dataset else {}),
    }


def write_latex_table(
    results_dir: Path,
    outcomes: list[str],
    regression_type: str = 'pooled',
) -> None:
    """LaTeX table of the pooled effects: beta (units of the metric) and its 95% CI.

    One row per metric, one column per condition; bold when the CI excludes 0.
    """
    from src.visualizations.statistical import (
        ANALYSIS_LABELS,
        ANALYSIS_ORDER,
        METRIC_GROUPS,
        METRIC_LABELS,
        load_regression_results,
    )

    reg = load_regression_results(results_dir)
    if reg.is_empty():
        print('[WARN] No results found; skipping LaTeX table.')
        return
    reg = reg.filter(
        (pl.col('regression_type') == regression_type)
        & pl.col('metric').is_in(outcomes)
    )
    lookup = {
        (r['analysis_type'], r['metric']): (r['beta'], r['ci_lower'], r['ci_upper'])
        for r in reg.iter_rows(named=True)
    }
    present_analyses = [a for a in ANALYSIS_ORDER if any(k[0] == a for k in lookup)]
    present_metrics = {k[1] for k in lookup}
    n_total = len(present_analyses) + 1
    col_headers = ' & '.join(ANALYSIS_LABELS.get(a, a) for a in present_analyses)

    lines: list[str] = [
        r'\begin{table}[htbp]',
        r'\centering',
        (
            r'\caption{Mean paired difference $\hat\beta$ (treatment $-$ control) '
            r'in the original units of each metric, pooled over the evaluation '
            r'datasets, with 95\% confidence interval in brackets. Standard errors '
            r'are clustered on the union of control and treatment model ids. Bold: '
            r'the interval excludes 0.}'
        ),
        r'\label{tab:regression_results}',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{l' + 'r' * len(present_analyses) + r'}',
        r'\toprule',
        f' & {col_headers} \\\\',
        r'\midrule',
    ]
    for group_name, group_metrics in METRIC_GROUPS.items():
        group_outcomes = [
            m for m in group_metrics if m in outcomes and m in present_metrics
        ]
        if not group_outcomes:
            continue
        lines.append(
            r'\multicolumn{' + str(n_total) + r'}{l}{\textit{' + group_name + r'}} \\'
        )
        for metric in group_outcomes:
            cells = []
            for analysis in present_analyses:
                entry = lookup.get((analysis, metric))
                if entry is None:
                    cells.append('---')
                    continue
                beta, lo, hi = entry
                b = f'{beta:.3f}'
                if np.sign(lo) == np.sign(hi):
                    b = r'\mathbf{' + b + '}'
                cells.append(f'${b}$ {{\\scriptsize $[{lo:.3f}, {hi:.3f}]$}}')
            lines.append(
                f'{METRIC_LABELS.get(metric, metric)} & {" & ".join(cells)} \\\\'
            )
        lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}', r'}', r'\end{table}']

    output_path = results_dir / f'latex_table___{regression_type}.tex'
    output_path.write_text('\n'.join(lines))
    print(f'\n[Saved] LaTeX table to {output_path}')


def write_obs_table(
    df: pl.DataFrame,
    results_dir: Path,
) -> None:
    """Write a LaTeX table with the number of
    observations per analysis type and dataset."""
    from src.visualizations.statistical import (
        ANALYSIS_LABELS,
        ANALYSIS_ORDER,
        DATASET_LABELS,
    )

    datasets = sorted(df['dataset'].unique().to_list())
    present_analyses = [
        a for a in ANALYSIS_ORDER if a in df['analysis_type'].unique().to_list()
    ]

    # Count pairs (divide by 2 since each pair has a control and treatment row)
    counts = (
        df.group_by(['analysis_type', 'dataset'])
        .agg((pl.len() // 2).alias('n_pairs'))
        .sort(['analysis_type', 'dataset'])
    )

    # Build lookup: (analysis_type, dataset) -> n_pairs
    lookup = {
        (row['analysis_type'], row['dataset']): row['n_pairs']
        for row in counts.iter_rows(named=True)
    }

    ds_headers = ' & '.join(DATASET_LABELS.get(d, d) for d in datasets)
    col_spec = 'l' + 'r' * (len(datasets) + 1)

    lines: list[str] = [
        r'\begin{table}[htbp]',
        r'\centering',
        (
            r'\caption{Number of matched pairs per pretraining '
            r'condition and evaluation dataset.}'
        ),
        r'\label{tab:obs_counts}',
        r'\begin{tabular}{' + col_spec + r'}',
        r'\toprule',
        f'Condition & {ds_headers} & Total \\\\',
        r'\midrule',
    ]

    for analysis in present_analyses:
        label = ANALYSIS_LABELS.get(analysis, analysis)
        row_counts = [lookup.get((analysis, d), 0) for d in datasets]
        total = sum(row_counts)
        cells = ' & '.join(str(c) for c in row_counts)
        lines.append(f'{label} & {cells} & {total} \\\\')

    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ]

    output_path = results_dir / 'obs_table.tex'
    output_path.write_text('\n'.join(lines))
    print(f'\n[Saved] Observations table to {output_path}')


if __name__ == '__main__':
    main()

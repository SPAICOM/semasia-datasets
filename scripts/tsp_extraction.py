import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import DictConfig
from tqdm.auto import tqdm

from src import remove_matching
from src.objects import Graph, LatentSpace

DATASET_SPLITS = {
    'cifar10': {'train', 'test'},
    'cifar100': {'train', 'test'},
    'mnist': {'train', 'test'},
    'fashion_mnist': {'train', 'test'},
    'imagenet-1k': {'validation', 'test'},
    'tiny-imagenet': {'train'},
    'celeba': {'train', 'test'},
    'shvn': {'train', 'test'},
}

logging.getLogger('httpx').setLevel(logging.WARNING)


def _serialize_metrics(metrics: dict) -> dict:
    """Prepare graph metrics for single-row Parquet serialization."""
    out = dict(metrics)
    if out.get('girth') == float('inf'):
        out['girth'] = None
    dd = out.get('degree_distribution')
    if dd is not None and isinstance(dd, np.ndarray):
        out['degree_distribution'] = [dd.tolist()]
    return out


def _load_embeddings(
    repo: str, split: str, model: str, local_root: Path | None = None
) -> np.ndarray:
    """Read the embeddings of one model, from ``local_root`` or else the HF cache.

    Never downloads: a model that is not cached raises ``LocalEntryNotFoundError``.
    """
    local = (
        None
        if local_root is None
        else local_root / split / model / 'part-00000.parquet'
    )
    if local is not None and local.exists():
        path = str(local)
    else:
        path = hf_hub_download(
            repo,
            f'{split}/{model}/part-00000.parquet',
            repo_type='dataset',
            local_files_only=True,
        )
    col = (
        pq.read_table(path, columns=['embedding']).column('embedding').combine_chunks()
    )
    return col.values.to_numpy(zero_copy_only=False).reshape(len(col), -1)


def _cached_models(
    repo: str, splits: list[str], local_root: Path | None = None
) -> set[str]:
    """Models with embeddings in the local cache (or ``local_root``) for every split."""
    root = Path(snapshot_download(repo, repo_type='dataset', local_files_only=True))
    roots = [root] if local_root is None else [root, local_root]
    per_split = [
        {p.parent.name for r in roots for p in (r / split).glob('*/part-*.parquet')}
        for split in splits
    ]
    return set.intersection(*per_split) if per_split else set()


def _select_models(cfg: DictConfig, cached: set[str]) -> pl.DataFrame:
    """Registry rows (name, macro_family, latent_dim, num_parameters) to process."""
    reg = pl.read_parquet(cfg.registry).select(
        'model_name', 'macro_family', 'latent_dim', 'num_parameters'
    )
    if cfg.macro_families is not None:
        reg = reg.filter(pl.col('macro_family').is_in(list(cfg.macro_families)))
    if cfg.model is not None:
        reg = reg.filter(pl.col('model_name').str.contains(cfg.model))
    if cfg.model_list is not None:
        path = Path(cfg.model_list)
        keep = (pl.read_csv(path) if path.suffix == '.csv' else pl.read_parquet(path))[
            'model_name'
        ]
        reg = reg.filter(pl.col('model_name').is_in(keep.to_list()))
    reg = reg.unique('model_name').sort('model_name')
    n_all = reg.height
    reg = reg.filter(pl.col('model_name').is_in(sorted(cached)))
    print(f'{reg.height} of {n_all} selected models have cached embeddings')
    return reg


def _signatures(cfg: DictConfig, latent: np.ndarray) -> tuple[dict, int]:
    """Subsample -> normalize -> reduce -> kNN graph -> signatures."""
    ls = LatentSpace(latent, seed=cfg.seed)

    if (cfg.preprocess.max_points > 0) and (ls.n_points > cfg.preprocess.max_points):
        ls = ls.subsample(
            n_points=cfg.preprocess.max_points,
            compute_prototypes=cfg.preprocess.prototypes.enable,
            n_samples=cfg.preprocess.prototypes.n_samples,
            seed=cfg.seed,
        )

    if cfg.preprocess.normalize is not None:
        cloud = ls.normalize(cfg.preprocess.normalize)
    else:
        cloud = ls.latent

    if cfg.preprocess.dim_reduction is not None:
        # The reduction starts from the normalized cloud (LatentSpace.reduce_dimensions
        # always works on the cloud it holds, so wrap the normalized one in a new
        # instance); no re-standardization or whitening after the projection.
        cloud = LatentSpace(cloud, seed=cfg.seed).reduce_dimensions(
            cfg.preprocess.dim_reduction,
            cfg.preprocess.dim_reduction_components,
            seed=cfg.seed,
        )

    if not np.isfinite(cloud).all():
        raise ValueError('non-finite values in the processed point cloud')

    graph = Graph.from_point_cloud(
        cloud,
        k=cfg.graph.k,
        metric=cfg.graph.metric,
        weighted=cfg.graph.weighted,
        mutual=cfg.graph.mutual,
    )
    graph.compute_laplacian(cfg.graph.laplacian_normalization)
    raw = graph.compute_metrics(
        eigengap_k=cfg.graph.eigengap_k,
        metrics=list(cfg.graph.metrics),
        use_largest_component=cfg.graph.use_largest_component,
        n_jobs=cfg.graph.n_jobs,
    )
    return _serialize_metrics(raw), cloud.shape[1]


@hydra.main(
    config_path='../configs/hydra/',
    config_name='tsp_extraction',
    version_base='1.3',
)
def main(cfg: DictConfig) -> None:
    """Extract KNN-graph signatures from the (locally cached) latent spaces."""

    dataset_id: str = cfg.dataset.name.split('/')[-1]
    repo: str = f'{cfg.repo_id}/{cfg.prefix}{dataset_id}'
    cache_pattern: str = f'{cfg.repo_id}___{cfg.prefix}{dataset_id}'
    hub_pattern: str = f'datasets--{cfg.repo_id}--{cfg.prefix}{dataset_id}*'

    run_dir = Path(cfg.output_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    failed_path = run_dir / 'failed.csv'

    splits = [s for s in cfg.splits if s in DATASET_SPLITS[dataset_id]]
    local_root = Path(cfg.local_root) if cfg.local_root is not None else None
    models = _select_models(cfg, _cached_models(repo, splits, local_root))
    if cfg.limit is not None:
        models = models.head(int(cfg.limit))
    print(f'{models.height} models, run={cfg.run_name}, dataset={dataset_id}')

    n_done = n_skip = n_fail = 0
    t_start = time.time()
    for row in tqdm(models.iter_rows(named=True), total=models.height):
        model = row['model_name']
        for split in cfg.splits:
            if split not in DATASET_SPLITS[dataset_id]:
                continue
            out_path = run_dir / f'{dataset_id}__{split}__{model}.parquet'
            if out_path.exists():
                n_skip += 1
                continue
            try:
                t0 = time.time()
                latent = _load_embeddings(repo, split, model, local_root)
                t_load = time.time() - t0
                metrics, n_dims = _signatures(cfg, latent)
                pl.DataFrame(
                    {
                        'dataset': repo,
                        'split': split,
                        'model': model,
                        'macro_family': row['macro_family'],
                        'latent_dim': row['latent_dim'],
                        'embedding_dim': int(latent.shape[1]),
                        'num_parameters': row['num_parameters'],
                        'n_points': min(latent.shape[0], cfg.preprocess.max_points)
                        if cfg.preprocess.max_points > 0
                        else latent.shape[0],
                        'n_dims_used': n_dims,
                        'seed': cfg.seed,
                        'pca_random_state': int(
                            np.random.default_rng(cfg.seed).integers(2**31)
                        )
                        if cfg.preprocess.dim_reduction == 'pca'
                        else None,
                        'k': cfg.graph.k,
                        'run_name': cfg.run_name,
                        'seconds_load': t_load,
                        'seconds_total': time.time() - t0,
                        **metrics,
                    }
                ).write_parquet(out_path)
                n_done += 1
                if cfg.cleanup_cache:
                    remove_matching(
                        '~/.cache/huggingface/datasets/', f'{cache_pattern}*'
                    )
                    remove_matching('~/.cache/huggingface/hub/', hub_pattern)
            except Exception as e:  # noqa: BLE001 (count the failure and go on)
                n_fail += 1
                msg = f'{type(e).__name__}: {e}'.replace('\n', ' ').replace('"', "'")
                print(f"Error processing model '{model}', split '{split}': {msg}")
                with open(failed_path, 'a') as f:
                    if f.tell() == 0:
                        f.write('time,model,split,error\n')
                    f.write(f'{datetime.now().isoformat()},{model},{split},"{msg}"\n')

    print(
        f'done={n_done} skipped={n_skip} failed={n_fail} '
        f'elapsed={time.time() - t_start:.0f}s'
    )


if __name__ == '__main__':
    main()

"""
Check that every model of a dataset is on Hugging Face and is not empty.

For each dataset and split (from `configs/hydra/dataset/`), the repo is listed
once and compared with the pretrained timm models. A model is reported if:
    - missing: it has no parquet file in the split;
    - empty file: one of its parquet files has size 0;
    - shards: it has a different number of files than most models of the split.

With `footer=true` the footer of every parquet file is also read (slower), to
report unreadable files, an unexpected number of rows and an empty embedding.
Files that could not be downloaded are reported as `not checked`.

Problems are written to `check/<dataset>_report.parquet`
(rows: dataset, split, model, problem), overwritten at every run.

Usage:
    uv run scripts/check_hf_parquet.py
    uv run scripts/check_hf_parquet.py datasets=[cifar10,coco2017]
    uv run scripts/check_hf_parquet.py footer=true
"""

import io
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import httpx
import hydra
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import timm
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

DATASET_CONFIGS = Path(__file__).parent.parent / 'configs/hydra/dataset'
MAX_ATTEMPTS = 5


def dataset_splits() -> dict[str, list[str]]:
    """Map the name of each dataset (as in the repo id) to its splits."""
    configs = [OmegaConf.load(p) for p in DATASET_CONFIGS.glob('*.yaml')]
    return {c.name.split('/')[-1]: list(c.split) for c in configs}


def fetch_tail(url: str, length: int) -> bytes:
    """Last `length` bytes of a file, waiting when the Hub rate limit is hit."""
    headers = build_hf_headers() | {'Range': f'bytes=-{length}'}
    for attempt in range(MAX_ATTEMPTS):
        response = httpx.get(url, headers=headers, follow_redirects=True, timeout=60)
        if response.status_code != 429 or attempt == MAX_ATTEMPTS - 1:
            break
        wait = re.search(r't=(\d+)', response.headers.get('ratelimit', ''))
        time.sleep(int(wait.group(1)) + 1 if wait else 60)
    response.raise_for_status()
    return response.content


def read_footer(url: str) -> tuple[int, int | None] | str:
    """
    Return (rows, embedding length) of a parquet file, or the error message.

    The message starts with `unreadable` if the file is broken and with
    `not checked` if it could not be downloaded.
    """
    try:
        tail = fetch_tail(url, 2**16)
        # A parquet file ends with: footer, footer length (4 bytes), `PAR1`.
        needed = int.from_bytes(tail[-8:-4], 'little') + 8
        if tail[-4:] == b'PAR1' and needed > len(tail):
            tail = fetch_tail(url, needed)
    except httpx.HTTPError as e:
        return f'not checked: {e}'
    if tail[-4:] != b'PAR1':
        return 'unreadable: parquet magic bytes not found at the end of the file'
    try:
        footer = io.BytesIO(b'PAR1' + tail[-needed:])
        metadata = pq.read_metadata(footer)
        embedding = metadata.schema.to_arrow_schema().field('embedding').type
    except (OSError, KeyError, pa.ArrowException) as e:
        return f'unreadable: {e}'
    return metadata.num_rows, getattr(embedding, 'list_size', None)


def check_split(
    repo_id: str,
    revision: str,
    files: dict[str, dict[str, int]],
    expected: set[str],
    footer: bool,
    workers: int,
) -> dict[str, list[str]]:
    """Problems of each model of a split, given `files`: model -> path -> size."""
    problems: dict[str, list[str]] = defaultdict(list)

    for model in expected - files.keys():
        problems[model].append('missing')

    if not files:
        return problems

    usual_shards = Counter(len(f) for f in files.values()).most_common(1)[0][0]
    for model, shards in files.items():
        if any(size == 0 for size in shards.values()):
            problems[model].append('empty file')
        if len(shards) != usual_shards:
            problems[model].append(f'{len(shards)} shards instead of {usual_shards}')

    if not footer:
        return problems

    paths = [(m, p) for m, shards in files.items() for p, s in shards.items() if s > 0]
    urls = [
        hf_hub_url(repo_id, p, repo_type='dataset', revision=revision) for _, p in paths
    ]
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(read_footer, urls)
        rows: Counter[str] = Counter()
        incomplete: set[str] = set()
        for (model, path), result in zip(paths, tqdm(results, total=len(paths))):
            if isinstance(result, str):
                problems[model].append(f'{result[:200]} [{path}]')
                incomplete.add(model)
                continue
            rows[model] += result[0]
            if result[1] == 0:
                problems[model].append('empty embedding')

    if rows:
        usual_rows = Counter(rows.values()).most_common(1)[0][0]
        for model, n in rows.items():
            if n != usual_rows and model not in incomplete:
                problems[model].append(f'{n} rows instead of {usual_rows}')

    return problems


@hydra.main(
    config_path='../configs/hydra/',
    config_name='check_hf',
    version_base='1.3',
)
def main(cfg: DictConfig) -> None:
    check_dir = Path('check')
    check_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    expected = set(timm.list_models(pretrained=True))
    splits = dataset_splits()

    for dataset in cfg.datasets:
        repo_id = f'{cfg.hf.namespace}/{cfg.hf.repo_prefix}{dataset}'
        print(f'\n[INFO] {repo_id}')

        try:
            revision = api.dataset_info(repo_id).sha
            tree = api.list_repo_tree(
                repo_id, repo_type='dataset', revision=revision, recursive=True
            )
            # split -> model -> path -> size
            files: dict = defaultdict(lambda: defaultdict(dict))
            for entry in tree:
                path = PurePosixPath(entry.path)
                if path.suffix == '.parquet' and len(path.parts) == 3:
                    files[path.parts[0]][path.parts[1]][entry.path] = entry.size
        except Exception as e:  # noqa: BLE001
            print(f'[ERROR] {repo_id}: {e}')
            continue

        records: list[dict] = []
        for split in splits[dataset]:
            problems = check_split(
                repo_id=repo_id,
                revision=revision,
                files=files.get(split, {}),
                expected=expected,
                footer=cfg.footer,
                workers=cfg.workers,
            )
            counts = Counter(
                p.split(':')[0] if p.startswith(('unreadable', 'not checked')) else p
                for model_problems in problems.values()
                for p in model_problems
            )
            print(
                f'  {split}: {len(expected & files.get(split, {}).keys())}/'
                f'{len(expected)} models present, {len(problems)} with problems '
                f'{dict(counts)}'
            )
            records += [
                {'dataset': dataset, 'split': split, 'model': m, 'problem': p}
                for m, model_problems in sorted(problems.items())
                for p in model_problems
            ]

        schema = dict.fromkeys(['dataset', 'split', 'model', 'problem'], pl.String)
        pl.DataFrame(records, schema=schema).write_parquet(
            check_dir / f'{dataset}_report.parquet'
        )


if __name__ == '__main__':
    main()

"""Forest plots of the paired-difference effects (output of stat_analysis.py):
pooled (meta-analysis) and per dataset (appendix).

Usage:
    uv run scripts/plot_stat.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
from omegaconf import DictConfig

from src.visualizations.statistical import plot_forest, plot_forest_datasets


@hydra.main(
    config_path='../configs/hydra/',
    config_name='plot_stat',
    version_base='1.3',
)
def main(cfg: DictConfig) -> None:
    results_dir = Path(cfg.results_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stat_cases = cfg.get('stat_cases', ['raw'])

    print('\n[Forest plot]')
    plot_forest(results_dir, output_dir, stat_cases=stat_cases)
    plot_forest_datasets(results_dir, output_dir, stat_cases=stat_cases)

    print(f'\n[DONE] All figures saved to {output_dir}/')


if __name__ == '__main__':
    main()

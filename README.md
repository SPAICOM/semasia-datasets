<div align="center">

# SEMASIA: A Large-Scale Dataset of Semantically Structured Latent Representations

[Mario Edoardo Pandolfo](https://scholar.google.com/citations?user=wAeScL8AAAAJ)<sup>1,§</sup>,
[Enrico Grimaldi](https://scholar.google.com/citations?user=Y-31eCwAAAAJ)<sup>1,§</sup>,
[Lorenzo Marinucci](https://scholar.google.com/citations?user=_VdGlLoAAAAJ)<sup>1</sup>,
[Leonardo Di Nino](https://scholar.google.com/citations?user=4UdFEvAAAAAJ)<sup>1</sup>,
[Simone Fiorellino](https://scholar.google.com/citations?user=nKMc4GQAAAAJ)<sup>1</sup>,
[Sergio Barbarossa](https://scholar.google.com/citations?user=2woHFu8AAAAJ)<sup>1</sup>,
[Paolo Di Lorenzo](https://scholar.google.com/citations?user=VZYvspQAAAAJ)<sup>1</sup>

<sup>1</sup>Sapienza University of Rome

<p><sup>§</sup>Equal contribution</p>

</div>

<h5 align="center">
    
[![arXiv](https://img.shields.io/badge/Arxiv-2605.09485-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2605.09485)
[![License](https://img.shields.io/badge/Code%20License-MIT-yellow)](https://github.com/SPAICOM/semasia-datasets/blob/main/LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-SEMASIA-white?logo=huggingface&logoColor=FF9D00)](https://huggingface.co/collections/spaicom-lab/semasia)
[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/SPAICOM/semasia-datasets/blob/main/notebooks/semasia.py)

 <br>

</h5>

---

> [!NOTE]
> **Abstract**
>
> Neural networks learn latent representations that encode meaningful properties of input data and support downstream tasks. Beyond their predictive utility, these representations exhibit geometric structures in which proximity can reflect semantic relationships between concepts. Understanding this geometry is central to representation learning, mechanistic interpretability, and explainable AI, offering insights into how models organize knowledge and develop learned features. Comparing latent spaces across models is equally important for representation alignment, transfer and multimodal learning, federated systems, and semantic communication. Yet, progress in these areas remains constrained by the lack of large-scale, model-diverse, and metadata-rich resources for systematically studying latent geometry.
> To address this gap, we introduce SEMASIA, a large-scale collection of latent representations extracted from approximately 1,700 pretrained vision models across nine standard vision benchmarks. Each embedding is paired with structured metadata covering model architectures, training regimes, pretraining sources, and model scale. We showcase the resource through three complementary analyses. First, we characterize the semantic organization of individual latent spaces, identifying consistent clustering patterns and hierarchical structures in semantic neighborhoods. Second, we examine cross-model representation similarity and benchmark supervised mappings for aligning latent spaces. Third, we use large-scale regression analyses to investigate how pretraining-data complexity, specialization, transfer learning, data augmentation, and model scale relate to embedding geometry and probing performance. Together, these contributions establish SEMASIA as a reproducible benchmark for studying learned representations, evaluating alignment methods, and advancing heterogeneous, transferable, and interoperable AI systems.

<p align="center">
  <img src="img/conceptual_space.png" alt="Two-dimensional t-SNE projection of the latent space" width="80%">
  <br>
  <em>Two-dimensional t-SNE projection of the <code>aimv2_1b_patch14_224.apple_pt</code> 2048-dimensional latent space, populated with samples from seven SEMASIA benchmarks. Each benchmark forms its own cluster, but semantically overlapping concepts collapse onto shared neighborhoods regardless of source: flower images from Oxford Flowers and CIFAR-100 occupy the same region, as do large mammals and vehicles drawn from CIFAR-10, CIFAR-100, and Tiny-ImageNet (highlighted with the related origin dataset color).</em>
</p>

## Dependencies

This project uses [`uv`](https://github.com/astral-sh/uv) for Python dependency management and [`just`](https://github.com/casey/just) as the task runner.

### Install prerequisites

Install the required tools:

- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- [`just`](https://github.com/casey/just)

Follow the installation instructions from their official documentation.

### Setup the development environment

From the project root, run:

```bash
just setup
```

The `setup` recipe will:

- Create the `.venv` virtual environment (if it does not exist)
- Install all project dependencies using `uv`

After the command completes, the development environment will be ready to use. 🚀

## Analysis

All analyses are run via `just`. Configurations are managed with [Hydra](https://hydra.cc) and live in `configs/hydra/`. Recipes that take `*ARGS` (`timm-encode`, `scalability`, `scalability-step`) accept `key=value` overrides directly, e.g. `just scalability-step flops output_dir=results/scalability_small`. For any other recipe, run the underlying script with `uv run scripts/<script>.py key=value` (the script is shown in the recipe of the `justfile`). Run `just --list` for all recipes.

### Encoding

Before running any analysis on a new dataset, encode it with all available timm models:

```bash
just timm-encode DATASET   # encode locally without pushing to HuggingFace
just push DATASET          # push the encoded models of DATASET to HuggingFace + update the readme
```

### Statistical Analysis

Compute geometric and probing properties of latent spaces, then estimate how the pretraining conditions (dataset complexity, specialization, transfer learning, data augmentation, model scale) relate to them with a matched-pair analysis:

```bash
just compute-metrics DATASET        # compute stat metrics for a dataset
just compute-metrics-test DATASET   # quick test run limited to 5 models

# Two-phase workflow for large runs
just compute-download               # Phase 1: download and cache all latents
just compute-compute                # Phase 2: compute metrics from cached latents

just stat                           # matched-pair analysis on the precomputed metrics
just stat-plot                      # forest plots of the estimated effects
```

For each condition, the analysis pairs a control and a treatment model that are otherwise matched (same architecture and pretraining configuration, same pretraining tasks and learning paradigm). The effect of a condition on a metric is the mean paired difference `treatment - control`, per dataset and pooled over the datasets (CIFAR-10, Fashion-MNIST, MNIST, Oxford Flowers by default, see `configs/hydra/stat_analysis.yaml`). Because a model appears in many pairs, the 95% confidence intervals use a standard error clustered on the union of control and treatment model ids. Tables, the report and the per-dataset results are written to `results/stat/`, the figures to `results/figures/`.

### Scalability

Size of the published embeddings, cost of the extraction (FLOPs, throughput, GPU-hours) and the traces of the extraction run, written to `results/scalability/`:

```bash
just scalability                    # all analyses in configs/hydra/scalability.yaml
just scalability-step flops         # one analysis: hub | footers | columns | flops | throughput | dataloader | traces | tables
just scalability 'datasets=[cifar10,mnist]' output_dir=results/scalability_small
```

### Prototype Analysis

Compare prototype structures across pairs of models:

```bash
just proto-compare                             # default model pair from config
just proto-compare-dataset DATASET            # override dataset
just proto-compare-models MODEL_A MODEL_B     # override model pair
```

### Latent Space Alignment

Evaluate alignment methods (proto, CCA, linear) that transmit embeddings from model A into model B's space, and visualize the results:

```bash
just alignment                                 # run evaluation with config defaults
just alignment-plot                            # plot accuracy/MSE vs compression ratio (k)

# PC correlation heatmap between two models on a dataset
just plot-heatmap MODEL_A MODEL_B DATASET
```

Prototype-based alignment using lstsq probing on the transmitted space:

```bash
just proto-alignment                           # default config
just proto-alignment-dataset DATASET          # override dataset
just proto-alignment-models MODEL_A MODEL_B   # override model pair
```

## Notebooks

Interactive marimo notebooks for exploring the dataset and results are located in the `notebooks/` directory:

| Notebook | Description |
|---|---|
| `semasia.py` | Main dataset overview and exploration |
| `latent_exploration.py` | Visualize and explore individual latent spaces |
| `compare_latents.py` | Side-by-side comparison of latent spaces |
| `model_semantics.py` | Semantic structure of a model's latent space sampled across multiple datasets |
| `models_exploration_analysis.py` | Model registry EDA |
| `prototype_alignment.py` | Interactive prototype-based alignment walkthrough |
| `section2.py` | Experiments from Section 2 of the paper |
| `semasia_slides.py` | Slides presenting SEMASIA |

To launch the marimo editor for all notebooks, run:

```bash
just marimo
```

This opens the marimo notebook editor (`marimo edit .`) via `uv`, letting you browse and run any notebook in the project. Alternatively, you can open the main notebook directly in the browser via the badge at the top of this README.

## Citation

If you find this code useful for your research, please consider citing the following paper:

```bibtex
@misc{pandolfo2026semasialargescaledatasetsemantically,
      title={SEMASIA: A Large-Scale Dataset of Semantically Structured Latent Representations}, 
      author={Mario Edoardo Pandolfo and Enrico Grimaldi and Lorenzo Marinucci and Leonardo Di Nino and Simone Fiorellino and Sergio Barbarossa and Paolo Di Lorenzo},
      year={2026},
      eprint={2605.09485},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.09485}, 
}
```

## Used Technologies

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=%white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Hydra](https://img.shields.io/badge/Hydra-89CFF0?style=for-the-badge&logo=hyperland&logoColor=white)

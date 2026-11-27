<h1 align="center">PepNet</h1>

<p align="center">
  Predicting the membrane permeability of cyclic peptides with a descriptor-based baseline,
  a custom CNN trained on 2D molecule depictions, a fine-tuned Vision Transformer, and a
  graph neural network trained on the molecular graph.
</p>

<p align="center">
    <a href="LICENSE">
        <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg" /></a>
</p>

This repository was built for the **AI4Chemistry** course project by Ziad El Malki, Colleen Lonfat,
and Lennard Reihs. It explores four complementary representations of a molecule for predicting
cyclic peptide permeability from the [CycPeptMPDB](http://cycpeptmpdb.com/) database:

1. **Baseline** — linear models, Random Forest and Gradient Boosting trained on RDKit
   molecular descriptors (TPSA, molecular weight, H-bond donors/acceptors, functional
   group counts, ...).
2. **PepNet** — a convolutional neural network trained directly on 2D RDKit depictions of
   the peptides, learning permeability from the rendered structure.
3. **ViT** — a fine-tuned [`google/vit-base-patch16-224-in21k`](https://huggingface.co/google/vit-base-patch16-224-in21k)
   Vision Transformer, trained on the same molecule images as PepNet.
4. **GNN** — a message-passing graph neural network trained directly on each peptide's
   molecular graph (atoms as nodes, bonds as edges), rather than a rendered image or a
   fixed descriptor table.

All four models are trained and evaluated on the exact same 80/10/10 train/val/test split
over the same 7718 peptides (see [`scripts/00_Split_Assignment.py`](scripts/00_Split_Assignment.py)),
so their metrics below are directly comparable.

## Repository structure

```
PepNet/
├── scripts/                 Numbered pipeline scripts, meant to be run in order
├── notebooks/                Exploratory notebooks (baseline tests, ViT tuning)
├── data/                     Generated datasets (empty in git, populated by scripts 01-02)
├── results/                  Metrics, predictions, and plots from our training runs
│   └── plots/
├── environment-linux.yml     Conda environment (Linux)
├── environment-macos.yml     Conda environment (macOS)
└── CITATION.cff
```

## Getting started

### 1. Set up the environment

```shell
conda env create -f environment-linux.yml   # or environment-macos.yml on macOS
conda activate pepnet
```

### 2. Download and clean the data

```shell
cd scripts
python 01_CycPept_Download.py
python 02_CycPept_Cleaning.py
```

This downloads `CycPeptMPDB_Peptide_All.csv` and writes a cleaned version to `data/`.

### 3. Compute the canonical train/val/test split

```shell
python 00_Split_Assignment.py
```

Writes `data/split_assignment.csv`, a single 80/10/10 split (keyed by peptide ID) that
every model below reads, so all four are evaluated on the exact same held-out peptides.

### 4. Baseline models (linear models, Random Forest, Gradient Boosting)

```shell
python 07_Baseline.py
```

Trains and grid-searches linear/Ridge/Lasso/Random Forest/Gradient Boosting regressors on
molecular descriptors (including two descriptors motivated by cyclic-peptide
"chameleonicity" - see [Feature engineering](#feature-engineering-chameleonicity-of-cyclic-peptides)
below), and reports MSE/MAE/R²/accuracy on the canonical held-out test set.

### 5. PepNet (CNN on molecule images)

```shell
python 03_PepNet_DataGenerator.py   # renders SMILES to images, stores them in an HDF5 file
python 04_Data_Augmentor.py         # augments the image dataset
python 05_Train_PepNet.py           # trains the CNN and saves metrics/predictions to results/
```

### 6. ViT fine-tuning

```shell
python 03_PepNet_DataGenerator.py   # if not already run
python 04_Data_Augmentor.py         # if not already run
python 06_ViT_Tuning.py
```

or run interactively with [`notebooks/02_ViT_Tuning.ipynb`](notebooks/02_ViT_Tuning.ipynb).

### 7. GNN (message passing on the molecular graph)

```shell
python 08_GNN_GraphBuilder.py       # builds per-peptide atom/bond graphs
python 09_Train_GNN.py
```

## Results

All four models are evaluated on the same held-out 773-peptide test split (see
[`scripts/00_Split_Assignment.py`](scripts/00_Split_Assignment.py)). Hyperparameters are
selected by explicit validation-set performance everywhere in this repo (fit on train,
score every candidate config on the validation split, touch the test set only once) -
rather than, say, scikit-learn's `GridSearchCV` internal cross-validation on the training
set alone, which we found picks a config that doesn't always generalize best to the
separate validation/test split we actually care about (see
[Feature engineering](#feature-engineering-chameleonicity-of-cyclic-peptides) below for
where this showed up). Full predictions, training curves and prediction scatter plots are
in [`results/`](results/) and [`results/plots/`](results/plots/):

| Model | Test MSE | Test MAE | Test R² | Accuracy (within 15%) |
|-------|----------|----------|---------|------------------------|
| Baseline (Gradient Boosting on RDKit + chameleonicity descriptors) | **0.214** | **0.352** | **0.664** | **94.3%** |
| GNN (message passing on molecular graph) | 0.284 | 0.406 | 0.554 | 90.2% |
| PepNet (CNN on 2D depictions) | 0.457 | — | — | 84.2% |
| ViT (fine-tuned `vit-base-patch16-224-in21k`) | 0.653 | — | — | 72.2% |

The clearest finding here is that the descriptor-based baseline outperforms every deep
learning model we tried, including a GNN trained on the actual molecular graph. The GNN
in turn clearly outperforms both image-based models, consistent with the idea that
working with the molecule's real structure (atoms/bonds, or well-chosen global
descriptors) is more sample-efficient than learning from a rendered 2D depiction — on a
dataset of this size (~6.2k training peptides), that structural prior seems to matter
more than model capacity. We see this as a genuine, slightly humbling result rather than
one to downplay: on this task and at this data scale, a carefully engineered feature set
beats representation learning from pixels.

Training curves and prediction scatter plots are available in [`results/plots/`](results/plots/).

## Feature engineering: chameleonicity of cyclic peptides

The baseline's original 14 hand-picked descriptors + functional-group counts ignore most
of the ~230 RDKit descriptors already present in the cleaned CycPeptMPDB export, including
a few specific to the permeability literature. Cyclic peptides are known to show
"chameleonic" behavior: intramolecular hydrogen bonding lets a peptide fold into a
"closed" conformation that buries its polar groups (presenting a small polar surface area
to a membrane) while unfolding into an "open" conformation that exposes those same groups
to water - so the *same molecule* can look nonpolar to a membrane and polar to water,
which 2D descriptors can't capture. The dataset carries exactly the descriptors this
hypothesis calls for: `CHCl3_3DPSA` and `H2O_3DPSA`, the 3D polar surface area of the
lowest-energy conformer in a membrane-mimetic (low-dielectric) vs. aqueous (high-
dielectric) environment.

**Integrity check first.** Before using any of these extra columns, we checked whether
`Permeability` (the prediction target) is itself derived from other assay columns in the
CSV: `PAMPA` turns out to correlate 0.996 with `Permeability` (99.1% exact match), and
`Caco2`/`MDCK`/`RRCK` correlate 0.73-0.91 - `Permeability` is a consolidated value across
assays, not an independent measurement. `PAMPA`, `Caco2`, `MDCK`, `RRCK`, `R_Caco2`, and
`R_RRCK` are therefore excluded from every feature set below; using them would mean
predicting the target from (mostly) itself.

**A surprising first result.** On their own, `CHCl3_3DPSA`, `H2O_3DPSA`, and their
difference (a chameleonicity proxy) each have essentially zero linear correlation with
`Permeability` in this dataset (|r| < 0.02) - much weaker than single-assay literature on
macrocycle permeability would suggest. Our working explanation is assay heterogeneity:
CycPeptMPDB aggregates measurements from 45 papers and 2 patents across different assay
protocols (PAMPA dominates at ~90%, but Caco2/MDCK/RRCK are mixed in), which plausibly
dilutes a real effect that's sensitive to measurement conditions. Rather than stop at
that negative correlation, we tested the hypothesis properly with a model that can pick
up nonlinear/conditional effects a Pearson correlation would miss.

**Ablation** (`scripts/10_Descriptor_Ablation.py`, full log in
[`results/metrics_Descriptor_Ablation.txt`](results/metrics_Descriptor_Ablation.txt)),
Random Forest and Gradient Boosting compared across three feature sets, same canonical
split, hyperparameters selected by validation MSE:

| Feature set | # features | Test MSE | Test MAE | Test R² | Accuracy (within 15%) |
|---|---|---|---|---|---|
| A: original hand-picked | 99 | 0.238 | 0.364 | 0.625 | 92.8% |
| B: + chameleonicity descriptors | 106 | **0.206** | 0.349 | 0.676 | **95.1%** |
| C: full (all 215 safe descriptors) | 215 | 0.200 | **0.339** | **0.686** | 93.7% |

Set B (hand-picked + `CHCl3_3DPSA`/`H2O_3DPSA`/their delta + `qed`/`PC1`/`PC2`/`MolLogP`)
clearly beats the original set A. Set C edges out B slightly on MSE/MAE/R², but B has the
best accuracy-within-15% of the three and is far more interpretable (106 chemically
motivated features vs. 215, several of them collinear VSA/BCUT2D bins) - we promoted B,
not C, into the production baseline (`scripts/07_Baseline.py`) as the better tradeoff,
and kept C as a documented data point rather than the shipped model.

In the full (215-feature) model's feature importances, `H2O_3DPSA` and `CHCl3_3DPSA`
both land in the top 10 (`MolLogP` is the single strongest feature, followed by
`H2O_3DPSA`), which does support the original chameleonicity hypothesis - these
descriptors matter a lot more than their ~0 raw correlation with the target would
suggest, once a model can combine them with everything else. One honest caveat: tree
ensemble feature importances are sensitive to correlated features and to which model
won the validation comparison (Random Forest vs. Gradient Boosting put these two
descriptors in different relative positions across reruns of this experiment), so we'd
treat the *ranking* as suggestive rather than a precise, stable ordering - the more
robust finding is that the chameleonicity-descriptor feature set (B) reliably beats the
original hand-picked set (A) across reruns, not the exact importance value of any one
feature.

**Data source.** CycPeptMPDB: Li, J.; Yanagisawa, K.; Sugita, M.; Fujie, T.; Ohue, M.;
Akiyama, Y. *CycPeptMPDB: A Comprehensive Database of Membrane Permeability of Cyclic
Peptides.* J. Chem. Inf. Model. 2023, 63 (7), 2240-2250.
[doi:10.1021/acs.jcim.2c01573](https://doi.org/10.1021/acs.jcim.2c01573).

## License

This project is licensed under the [MIT License](LICENSE).

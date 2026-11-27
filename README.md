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
molecular descriptors, and reports MSE/MAE/R² on the canonical held-out test set.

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
[`scripts/00_Split_Assignment.py`](scripts/00_Split_Assignment.py)), with hyperparameters
selected on the validation set only. Full predictions, training curves and prediction
scatter plots are in [`results/`](results/) and [`results/plots/`](results/plots/):

| Model | Test MSE | Test MAE | Test R² | Accuracy (within 15%) |
|-------|----------|----------|---------|------------------------|
| Baseline (Random Forest on RDKit descriptors) | **0.240** | **0.369** | **0.623** | **92.6%** |
| GNN (message passing on molecular graph) | 0.284 | 0.406 | 0.554 | 90.2% |
| PepNet (CNN on 2D depictions) | 0.457 | — | — | 84.2% |
| ViT (fine-tuned `vit-base-patch16-224-in21k`) | 0.653 | — | — | 72.2% |

The clearest finding here is that the simple descriptor-based baseline (14 global RDKit
descriptors + functional-group counts, fed to a Random Forest) outperforms every deep
learning model we tried, including a GNN trained on the actual molecular graph. The GNN
in turn clearly outperforms both image-based models, consistent with the idea that
working with the molecule's real structure (atoms/bonds, or well-chosen global
descriptors) is more sample-efficient than learning from a rendered 2D depiction — on a
dataset of this size (~6.2k training peptides), that structural prior seems to matter
more than model capacity. We see this as a genuine, slightly humbling result rather than
one to downplay: on this task and at this data scale, a carefully engineered feature set
beats representation learning from pixels.

Training curves and prediction scatter plots are available in [`results/plots/`](results/plots/).

## License

This project is licensed under the [MIT License](LICENSE).

"""Single source of truth for the train/val/test split used by every model in this repo.

Historically the descriptor baseline (07_Baseline.py) and the image-based models
(PepNet/ViT, via 04_Data_Augmentor.py) each computed their own independent
train/val/test split. Both used an 80/10/10-ish split with no leakage within
their own pipeline, but the two splits didn't contain the same peptides, so
cross-model metric comparisons in the README were only directionally
meaningful, not a true head-to-head benchmark.

This script computes ONE split, over the same filtered+ordered dataframe that
03_PepNet_DataGenerator.py uses to build PepNet_data.h5 (filter Permeability
!= -10, reset_index), and writes it to data/split_assignment.csv keyed by the
peptide's CycPeptMPDB ID. Every other script should read its split membership
from this file rather than recomputing one, so "train"/"val"/"test" means the
exact same set of peptides everywhere in the repo.
"""

import numpy as np
import pandas as pd

SEED = 69
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1

if __name__ == '__main__':
    df = pd.read_csv('../data/cycpeptdb_clean.csv')
    df = df[df['Permeability'] != -10].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(df))
    n_train = int(len(indices) * TRAIN_FRAC)
    n_val = int(len(indices) * VAL_FRAC)

    split = np.empty(len(df), dtype=object)
    split[indices[:n_train]] = 'train'
    split[indices[n_train:n_train + n_val]] = 'val'
    split[indices[n_train + n_val:]] = 'test'

    out = pd.DataFrame({
        'row_index': np.arange(len(df)),  # position in PepNet_data.h5 (images/permeability datasets)
        'ID': df['ID'],
        'SMILES': df['SMILES'],
        'Permeability': df['Permeability'],
        'split': split,
    })
    out.to_csv('../data/split_assignment.csv', index=False)

    counts = out['split'].value_counts()
    print(f"Wrote data/split_assignment.csv: "
          f"{counts.get('train', 0)} train / {counts.get('val', 0)} val / {counts.get('test', 0)} test")

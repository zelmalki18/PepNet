"""Builds a molecular-graph representation of every peptide for the GNN model
(scripts/09_Train_GNN.py), as a research extension beyond the CNN/ViT image-based
models: instead of rendering the molecule to a 2D depiction and treating permeability
prediction as an image-regression problem, this represents each peptide as its actual
bonded graph (atoms as nodes, bonds as edges) and lets a message-passing network learn
directly over molecular topology.

Reads data/split_assignment.csv (the canonical split - see 00_Split_Assignment.py) so
every peptide here carries the same train/val/test label used by the baseline and
PepNet/ViT, keeping all four models comparable on the same held-out test peptides.

Atom features (one-hot blocks, concatenated):
  - element: C, N, O, S, F, Cl, Br, P, other           (9)
  - degree: 0, 1, 2, 3, 4+                              (5)
  - formal charge: -1, 0, +1, other                     (4)
  - total numH (implicit+explicit): 0, 1, 2, 3+         (4)
  - hybridization: SP, SP2, SP3, other                  (4)
  - is aromatic                                         (1)
  - is in ring                                          (1)
Total: 28 dims per atom.

Bond features (one-hot blocks, concatenated):
  - bond type: single, double, triple, aromatic, other  (5)
  - is conjugated                                       (1)
  - is in ring                                           (1)
Total: 7 dims per bond. Each bond is stored as two directed edges (i->j and j->i)
so the message-passing step in 09_Train_GNN.py can aggregate over both directions.
"""

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

ELEMENTS = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'P']  # + "other" bucket
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def one_hot(value, choices):
    vec = [0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else len(choices)] = 1
    return vec


def bucket_one_hot(value, buckets):
    # buckets is a list of ints; last bucket means "this value or more"
    vec = [0] * len(buckets)
    for i, b in enumerate(buckets):
        if value == b or (i == len(buckets) - 1 and value >= b):
            vec[i] = 1
            break
    return vec


def atom_features(atom):
    feats = []
    feats += one_hot(atom.GetSymbol(), ELEMENTS)
    feats += bucket_one_hot(atom.GetDegree(), [0, 1, 2, 3, 4])
    charge = atom.GetFormalCharge()
    feats += one_hot(charge if charge in (-1, 0, 1) else 'other', [-1, 0, 1])
    feats += bucket_one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
    hyb = atom.GetHybridization()
    feats += one_hot(hyb, [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3])
    feats.append(1 if atom.GetIsAromatic() else 0)
    feats.append(1 if atom.IsInRing() else 0)
    return feats


def bond_features(bond):
    feats = []
    feats += one_hot(bond.GetBondType(), BOND_TYPES)
    feats.append(1 if bond.GetIsConjugated() else 0)
    feats.append(1 if bond.IsInRing() else 0)
    return feats


def mol_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    node_feats = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)

    src, dst, edge_feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ef = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        edge_feats += [ef, ef]

    if len(src) == 0:
        # Single-atom / no-bond edge case: add a dummy self-loop so the graph has >=1 edge.
        src, dst = [0], [0]
        edge_feats = [[0] * 7]

    edge_index = np.array([src, dst], dtype=np.int64)
    edge_attr = np.array(edge_feats, dtype=np.float32)

    return node_feats, edge_index, edge_attr


if __name__ == '__main__':
    split_df = pd.read_csv('../data/split_assignment.csv')

    graphs = []
    n_failed = 0
    for _, row in split_df.iterrows():
        result = mol_to_graph(row['SMILES'])
        if result is None:
            n_failed += 1
            continue
        node_feats, edge_index, edge_attr = result
        graphs.append({
            'id': int(row['ID']),
            'split': row['split'],
            'label': float(row['Permeability']),
            'x': torch.tensor(node_feats),
            'edge_index': torch.tensor(edge_index),
            'edge_attr': torch.tensor(edge_attr),
        })

    print(f"Built {len(graphs)} molecular graphs ({n_failed} SMILES failed to parse).")
    n_atoms = [g['x'].shape[0] for g in graphs]
    print(f"Atoms per peptide: min={min(n_atoms)}, max={max(n_atoms)}, mean={np.mean(n_atoms):.1f}")

    torch.save(graphs, '../data/PepNet_graphs.pt')
    print("Saved to ../data/PepNet_graphs.pt")

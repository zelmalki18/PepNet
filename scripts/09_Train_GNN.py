"""Trains a message-passing graph neural network (MPNN) directly on each peptide's
molecular graph (see 08_GNN_GraphBuilder.py / data/PepNet_graphs.pt), as a third
representation of the molecule alongside the descriptor baseline (07_Baseline.py) and
the 2D-depiction CNN/ViT (05_Train_PepNet.py / 06_ViT_Tuning.py).

Hypothesis: a model that operates on the actual bonded graph (atoms + bonds) rather
than a rendered image of it, or a fixed table of global descriptors, can learn
structure-permeability relationships (e.g. which substructures correlate with membrane
crossing) more directly, and should be at least competitive with the image-based models.

Evaluation uses the same canonical train/val/test split as every other model in this
repo (data/split_assignment.csv), so the MSE/MAE/R2/accuracy numbers below are directly
comparable to results/metrics_PepNet.txt, results/ViT_Tuned_Metrics.txt and
results/metrics_Baseline.txt.

Mirrors the grid-search structure of 05_Train_PepNet.py: the model is freshly
reinitialized for every hyperparameter configuration (no accidental weight reuse across
configs), and the test set is only touched once, after the best config is chosen by
validation MSE.
"""

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NODE_DIM = 28
EDGE_DIM = 7  # bond type one-hot (4 known + 1 "other" bucket) + conjugated + in-ring


class GraphDataset(Dataset):
    def __init__(self, graphs):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


def collate_graphs(batch):
    """Merges a list of single-molecule graphs into one block-diagonal batch graph,
    the same trick torch_geometric's DataLoader does internally: concatenate all nodes
    and edges, offsetting each graph's edge_index by the number of nodes seen so far,
    and track which output graph each node belongs to (batch_vec) for pooling."""
    x_list, edge_index_list, edge_attr_list, batch_vec_list, labels = [], [], [], [], []
    node_offset = 0
    for i, g in enumerate(batch):
        n_nodes = g['x'].shape[0]
        x_list.append(g['x'])
        edge_index_list.append(g['edge_index'] + node_offset)
        edge_attr_list.append(g['edge_attr'])
        batch_vec_list.append(torch.full((n_nodes,), i, dtype=torch.long))
        labels.append(g['label'])
        node_offset += n_nodes

    return {
        'x': torch.cat(x_list, dim=0),
        'edge_index': torch.cat(edge_index_list, dim=1),
        'edge_attr': torch.cat(edge_attr_list, dim=0),
        'batch_vec': torch.cat(batch_vec_list, dim=0),
        'label': torch.tensor(labels, dtype=torch.float32),
        'num_graphs': len(batch),
    }


class MPNNLayer(nn.Module):
    """One round of edge-conditioned message passing: each edge's message is the
    sender's hidden state transformed by a small MLP conditioned on the bond features,
    messages are summed per destination node, then a GRU-style update combines the
    aggregated message with the node's previous hidden state."""

    def __init__(self, hidden_dim, edge_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim * hidden_dim),
        )
        self.update = nn.GRUCell(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        n_nodes = h.shape[0]

        edge_weight = self.edge_mlp(edge_attr).view(-1, self.hidden_dim, self.hidden_dim)
        messages = torch.bmm(edge_weight, h[src].unsqueeze(-1)).squeeze(-1)

        agg = torch.zeros(n_nodes, self.hidden_dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, messages)

        return self.update(agg, h)


class MPNN(nn.Module):
    def __init__(self, node_dim=NODE_DIM, edge_dim=EDGE_DIM, hidden_dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([MPNNLayer(hidden_dim, edge_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2: mean + sum pooling concatenated
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x = batch['x'].to(DEVICE)
        edge_index = batch['edge_index'].to(DEVICE)
        edge_attr = batch['edge_attr'].to(DEVICE)
        batch_vec = batch['batch_vec'].to(DEVICE)
        num_graphs = batch['num_graphs']

        h = torch.relu(self.embed(x))
        for layer in self.layers:
            h = self.dropout(layer(h, edge_index, edge_attr))

        hidden_dim = h.shape[1]
        sum_pool = torch.zeros(num_graphs, hidden_dim, device=DEVICE, dtype=h.dtype)
        sum_pool.index_add_(0, batch_vec, h)
        counts = torch.zeros(num_graphs, device=DEVICE, dtype=h.dtype).index_add_(
            0, batch_vec, torch.ones(h.shape[0], device=DEVICE, dtype=h.dtype)
        )
        mean_pool = sum_pool / counts.unsqueeze(-1)

        graph_repr = torch.cat([mean_pool, sum_pool], dim=-1)
        return self.readout(graph_repr).squeeze(-1)


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n_examples = 0.0, 0
    criterion = nn.MSELoss()

    for batch in loader:
        target = batch['label'].to(DEVICE)
        if training:
            optimizer.zero_grad()
        pred = model(batch)
        loss = criterion(pred, target)
        if training:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * batch['num_graphs']
        n_examples += batch['num_graphs']

    return total_loss / n_examples


def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(batch).cpu().numpy())
            targets.append(batch['label'].numpy())
    return np.concatenate(preds), np.concatenate(targets)


if __name__ == '__main__':
    graphs = torch.load('../data/PepNet_graphs.pt', weights_only=False)
    train_graphs = [g for g in graphs if g['split'] == 'train']
    val_graphs = [g for g in graphs if g['split'] == 'val']
    test_graphs = [g for g in graphs if g['split'] == 'test']
    print(f"{len(train_graphs)} train / {len(val_graphs)} val / {len(test_graphs)} test graphs")

    val_loader = DataLoader(GraphDataset(val_graphs), batch_size=64, shuffle=False, collate_fn=collate_graphs)
    test_loader = DataLoader(GraphDataset(test_graphs), batch_size=64, shuffle=False, collate_fn=collate_graphs)

    hyperparameters = [
        {'hidden_dim': hd, 'num_layers': nl, 'learning_rate': lr, 'batch_size': bs, 'epochs': 60}
        for hd, nl, lr, bs in itertools.product([64, 128], [2, 3], [1e-3, 5e-4], [64])
    ]

    best_params = None
    best_val_loss = float('inf')
    best_state_dict = None
    loss_curves = {}

    for params in hyperparameters:
        torch.manual_seed(0)
        model = MPNN(hidden_dim=params['hidden_dim'], num_layers=params['num_layers']).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=1e-5)
        train_loader = DataLoader(
            GraphDataset(train_graphs), batch_size=params['batch_size'], shuffle=True, collate_fn=collate_graphs
        )

        train_losses = []
        config_best_val = float('inf')
        config_best_state = None
        for epoch in range(params['epochs']):
            train_loss = run_epoch(model, train_loader, optimizer)
            val_loss = run_epoch(model, val_loader)
            train_losses.append(train_loss)
            if val_loss < config_best_val:
                config_best_val = val_loss
                config_best_state = {k: v.clone() for k, v in model.state_dict().items()}

        tag = f"hd{params['hidden_dim']}_nl{params['num_layers']}_lr{params['learning_rate']}"
        print(f"[{tag}] best val MSE: {config_best_val:.4f}")
        loss_curves[tag] = train_losses

        plt.figure()
        plt.plot(train_losses)
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss (MSE)")
        plt.title(f"GNN training loss: {tag}")
        plt.savefig(f"../results/plots/GNN_losses_{tag}.png")
        plt.close()

        if config_best_val < best_val_loss:
            best_val_loss = config_best_val
            best_params = params
            best_state_dict = config_best_state

    print(f"\nBest hyperparameters: {best_params}")
    print(f"Best validation MSE: {best_val_loss:.4f}")

    best_model = MPNN(hidden_dim=best_params['hidden_dim'], num_layers=best_params['num_layers']).to(DEVICE)
    best_model.load_state_dict(best_state_dict)

    test_preds, test_targets = evaluate(best_model, test_loader)
    test_mse = float(np.mean((test_preds - test_targets) ** 2))
    test_mae = float(np.mean(np.abs(test_preds - test_targets)))
    ss_res = np.sum((test_targets - test_preds) ** 2)
    ss_tot = np.sum((test_targets - np.mean(test_targets)) ** 2)
    test_r2 = float(1 - ss_res / ss_tot)

    threshold = 0.15
    accuracy = float(np.mean(np.abs(test_preds - test_targets) < threshold * np.abs(test_targets)))

    print(f"Test MSE: {test_mse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test R2: {test_r2:.4f}")
    print(f"Test accuracy (within 15%): {accuracy * 100:.2f}%")

    with open('../results/metrics_GNN.txt', 'w') as f:
        f.write(f"Best hyperparameters: {best_params}\n")
        f.write(f"Validation MSE: {best_val_loss:.4f}\n")
        f.write(f"Test MSE: {test_mse:.4f}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")
        f.write(f"Test R2: {test_r2:.4f}\n")
        f.write(f"Test accuracy (within 15%): {accuracy * 100:.2f}%\n")

    pd.DataFrame({"True Values": test_targets, "Predicted Values": test_preds}).to_csv(
        '../results/predictions_GNN.csv', index=False
    )

    torch.save(best_model.state_dict(), '../results/Models/GNN.pth')

    plt.figure()
    index = list(range(len(test_targets)))
    plt.scatter(index, test_targets, label="True Values", s=10)
    plt.scatter(index, test_preds, label="Predicted Values", color="red", s=10)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("GNN: Predicted and True Values")
    plt.legend()
    plt.savefig("../results/plots/GNN_predictions.png")
    plt.close()

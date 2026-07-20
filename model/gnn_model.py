"""
Graph Neural Network for Drug-Drug Interaction (DDI) prediction.

Each drug's molecular graph is encoded separately with a shared GCN
encoder, the two graph embeddings are concatenated, and a classifier
head predicts one of three severity classes: safe / moderate / severe.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

NUM_NODE_FEATURES = 14  # len(ATOM_VOCAB) + 4 extra features, see smiles_to_graph.py
HIDDEN_DIM = 64
NUM_CLASSES = 3  # safe, moderate, severe


class MoleculeEncoder(nn.Module):
    def __init__(self, in_channels=NUM_NODE_FEATURES, hidden_channels=HIDDEN_DIM):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        graph_embedding = global_mean_pool(x, batch)  # (batch_size, hidden_channels)
        return graph_embedding


class DDIPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MoleculeEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, graph_a, graph_b):
        emb_a = self.encoder(graph_a.x, graph_a.edge_index, graph_a.batch)
        emb_b = self.encoder(graph_b.x, graph_b.edge_index, graph_b.batch)
        combined = torch.cat([emb_a, emb_b], dim=1)
        logits = self.classifier(combined)
        return logits


SEVERITY_LABELS = ["safe", "moderate", "severe"]

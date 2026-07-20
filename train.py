"""
Trains the DDIPredictor GNN on the labeled dataset in data/ddi_dataset_sample.csv.

Usage:
    python train.py --epochs 30 --lr 0.001

NOTE: the sample CSV has only a handful of rows for demonstration.
For a real submission, replace it with a full DrugBank-derived DDI dataset.
"""

import argparse
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from preprocessing.smiles_to_graph import smiles_to_graph
from model.gnn_model import DDIPredictor, SEVERITY_LABELS


def build_dataset(csv_path):
    df = pd.read_csv(csv_path)
    pairs = []
    for _, row in df.iterrows():
        graph_a = smiles_to_graph(row["smiles_a"])
        graph_b = smiles_to_graph(row["smiles_b"])
        label = SEVERITY_LABELS.index(row["severity"])
        pairs.append((graph_a, graph_b, label))
    return pairs


def train(epochs, lr, csv_path):
    pairs = build_dataset(csv_path)
    model = DDIPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        total_loss = 0
        for graph_a, graph_b, label in pairs:
            graph_a.batch = torch.zeros(graph_a.x.size(0), dtype=torch.long)
            graph_b.batch = torch.zeros(graph_b.x.size(0), dtype=torch.long)

            optimizer.zero_grad()
            logits = model(graph_a, graph_b)
            loss = loss_fn(logits, torch.tensor([label]))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} — loss: {total_loss/len(pairs):.4f}")

    torch.save(model.state_dict(), "ddi_model.pt")
    print("Saved trained weights to ddi_model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data", type=str, default="data/ddi_dataset_sample.csv")
    args = parser.parse_args()
    train(args.epochs, args.lr, args.data)

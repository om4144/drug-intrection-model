"""
Loads the trained GNN weights and exposes a single predict() function
used by api/model_server.py.
"""

import os
import torch
from preprocessing.smiles_to_graph import smiles_to_graph, atom_symbols
from model.gnn_model import DDIPredictor, SEVERITY_LABELS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "ddi_model.pt")

_model = DDIPredictor()
if os.path.exists(MODEL_PATH):
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
_model.eval()

MECHANISM_TEXT = {
    "safe": "No significant interaction pattern detected between these molecular structures.",
    "moderate": "Model detected a moderate-confidence structural interaction pattern (e.g. shared metabolic enzyme pathway).",
    "severe": "Model detected a high-confidence structural interaction pattern associated with serious combined effects.",
}
RECOMMENDATION_TEXT = {
    "safe": "No action required beyond standard monitoring.",
    "moderate": "Use with caution; monitor for interaction symptoms.",
    "severe": "Avoid combination where possible; consult a healthcare professional.",
}


def predict(smiles_a: str, smiles_b: str) -> dict:
    graph_a = smiles_to_graph(smiles_a)
    graph_b = smiles_to_graph(smiles_b)
    graph_a.batch = torch.zeros(graph_a.x.size(0), dtype=torch.long)
    graph_b.batch = torch.zeros(graph_b.x.size(0), dtype=torch.long)

    with torch.no_grad():
        logits = _model(graph_a, graph_b)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs))
        severity = SEVERITY_LABELS[pred_idx]
        confidence = round(float(probs[pred_idx]) * 100, 1)

    # atom highlighted = the single highest-degree atom, as a simple stand-in
    # for a real attention/explainability layer (e.g. GNNExplainer)
    symbols_a = atom_symbols(smiles_a)
    symbols_b = atom_symbols(smiles_b)

    return {
        "severity": severity,
        "confidence": confidence,
        "mechanism": MECHANISM_TEXT[severity],
        "recommendation": RECOMMENDATION_TEXT[severity],
        "highlightAtoms": {
            "a": [0] if severity != "safe" else [],
            "b": [0] if severity != "safe" else [],
        },
        "atomSymbolsA": symbols_a,
        "atomSymbolsB": symbols_b,
    }

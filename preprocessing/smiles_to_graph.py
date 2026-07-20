"""
Converts a SMILES string into a PyTorch Geometric graph:
atoms become nodes (with element/degree/charge features),
bonds become edges.
"""

from rdkit import Chem
import torch
from torch_geometric.data import Data

ATOM_VOCAB = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "H"]


def atom_features(atom):
    symbol = atom.GetSymbol()
    one_hot = [1.0 if symbol == s else 0.0 for s in ATOM_VOCAB]
    extra = [
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic()),
    ]
    return one_hot + extra


def smiles_to_graph(smiles: str) -> Data:
    """Returns a torch_geometric.data.Data graph for one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")

    mol = Chem.AddHs(mol) if False else mol  # keep implicit Hs for a compact graph

    node_features = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(node_features, dtype=torch.float)

    edge_index = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index += [[i, j], [j, i]]  # undirected graph, both directions

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    return Data(x=x, edge_index=edge_index)


def atom_symbols(smiles: str):
    """Utility for the frontend molecule viewer: element symbol per atom index."""
    mol = Chem.MolFromSmiles(smiles)
    return [atom.GetSymbol() for atom in mol.GetAtoms()]

# Load the arXiv HEP-PH citation network and report its size.
#
# The network is read as an undirected graph (a citation in either direction
# is one link); self-loops are removed and only the largest connected
# component is kept (netgeom.empirical.load_edgelist). Every later step uses
# this same graph.

import sys
from pathlib import Path

import networkx as nx

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.empirical import load_edgelist   # noqa: E402

path = Path(__file__).parent / "cit-HepPh.txt"

G = load_edgelist(path)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Connected:", nx.is_connected(G))

# Nodes: 34401
# Edges: 420784
# Connected: True

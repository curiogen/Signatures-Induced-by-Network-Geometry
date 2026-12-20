# Load the email-Enron network and report the size of its largest component.
# (Renamed from email.py in version 1: a script called email.py in the working
# folder hides the Python standard-library module "email", which networkx
# imports, so every script run from this folder failed.)
# Version 1: the shared loader is used (undirected, self-loops removed,
# largest connected component), the same as for the other datasets.

import sys
from pathlib import Path

import networkx as nx

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.empirical import load_edgelist   # noqa: E402

path = Path(__file__).parent / "email-Enron.txt"

G = load_edgelist(path)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Connected:", nx.is_connected(G))


# OUTPUT
# Nodes: 33696
# Edges: 180811
# Connected: True

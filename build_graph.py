import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

# Load data
nodes = pd.read_csv("nodes.csv")
edges = pd.read_csv("edges.csv")

# ----------------------------
# Encode Protocol (TCP=1, UDP=0)
# ----------------------------
edges["Protocol"] = edges["Protocol"].map({"TCP": 1, "UDP": 0})

# ----------------------------
# Normalize numerical edge features
# ----------------------------
numeric_cols = [
    "Port A", "Port B",
    "Packets A → B", "Bytes A → B",
    "Packets B → A", "Bytes B → A",
    "Duration", "Bits/s A → B", "Bits/s B → A",
    "Protocol"
]

scaler = MinMaxScaler()
edges[numeric_cols] = scaler.fit_transform(edges[numeric_cols])

# ----------------------------
# Build edge_index tensor
# ----------------------------
edge_index = torch.tensor(edges[["src", "dst"]].values.T, dtype=torch.long)

# ----------------------------
# Build edge_attr tensor
# ----------------------------
edge_attr = torch.tensor(edges[numeric_cols].values, dtype=torch.float)

# Number of nodes
num_nodes = nodes.shape[0]

# Save tensors
torch.save({
    "edge_index": edge_index,
    "edge_attr": edge_attr,
    "num_nodes": num_nodes
}, "graph_data.pt")

print("STEP 5 complete!")
print("edge_index shape:", edge_index.shape)
print("edge_attr shape:", edge_attr.shape)
print("num_nodes:", num_nodes)

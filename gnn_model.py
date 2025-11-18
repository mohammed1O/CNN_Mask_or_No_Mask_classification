import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data

# Load graph data
graph_data = torch.load("graph_data.pt")
edge_index = graph_data["edge_index"]
edge_attr = graph_data["edge_attr"]
num_nodes = graph_data["num_nodes"]

# ----------------------------
# Build a PyG Data object
# ----------------------------
# We'll use edge_attr as node features via simple aggregation
# Here, naive node features = sum of connected edge features
x = torch.zeros((num_nodes, edge_attr.shape[1]))
for i in range(edge_index.shape[1]):
    src, dst = edge_index[:, i]
    x[src] += edge_attr[i]
    x[dst] += edge_attr[i]

data = Data(x=x, edge_index=edge_index)

# ----------------------------
# Define GraphSAGE model
# ----------------------------
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x

# Model, optimizer, loss
model = GraphSAGE(in_channels=x.shape[1], hidden_channels=32, out_channels=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()  # Placeholder, can be changed for anomaly detection

# ----------------------------
# Forward pass example
# ----------------------------
model.train()
out = model(data.x, data.edge_index)
print("GraphSAGE forward pass output shape:", out.shape)

from sklearn.ensemble import IsolationForest

# Convert embeddings to numpy
embeddings = out.detach().numpy()

# Fit Isolation Forest
iso = IsolationForest(contamination=0.05, random_state=42)
iso.fit(embeddings)

# Predict anomalies (-1 = anomaly, 1 = normal)
labels = iso.predict(embeddings)

# Show anomalous nodes
anomalies = [nodes for nodes, l in enumerate(labels) if l == -1]
print("Anomalous nodes (IP indices):", anomalies)


import pandas as pd

# Load TCP and UDP conversation files
tcp = pd.read_csv("conversations_tcp.csv")
udp = pd.read_csv("conversations_udp.csv")

# Standardize UDP to match TCP (missing column "Flows")
udp["Flows"] = None   # so merge works with no issues

# Columns to keep
cols = [
    "Address A", "Port A",
    "Address B", "Port B",
    "Packets A → B", "Bytes A → B",
    "Packets B → A", "Bytes B → A",
    "Duration",
    "Bits/s A → B", "Bits/s B → A"
]

# Clean datasets
tcp_clean = tcp[cols].copy()
udp_clean = udp[cols].copy()

# Add protocol label
tcp_clean["Protocol"] = "TCP"
udp_clean["Protocol"] = "UDP"

# Merge into one dataset
flows = pd.concat([tcp_clean, udp_clean], ignore_index=True)

# Save clean dataset
flows.to_csv("flows_clean.csv", index=False)

print("Cleaning complete!")
print("Final shape:", flows.shape)
print("Columns:", flows.columns)


# ----------------------
# STEP 4: Build graph structure
# ----------------------

flows = pd.read_csv("flows_clean.csv")

# 1. Build node list (unique IPs)
nodes = pd.DataFrame()
nodes["ip"] = pd.unique(flows[["Address A", "Address B"]].values.ravel())

# Give each IP an integer ID
nodes["node_id"] = range(len(nodes))

# Save nodes
nodes.to_csv("nodes.csv", index=False)

# 2. Map IPs → node_id for edges
ip_to_id = dict(zip(nodes["ip"], nodes["node_id"]))

# Build edges dataframe
edges = pd.DataFrame()
edges["src"] = flows["Address A"].map(ip_to_id)
edges["dst"] = flows["Address B"].map(ip_to_id)

# Add edge features
edge_feature_cols = [
    "Port A", "Port B",
    "Packets A → B", "Bytes A → B",
    "Packets B → A", "Bytes B → A",
    "Duration", "Bits/s A → B", "Bits/s B → A",
    "Protocol"
]

edges = pd.concat([edges, flows[edge_feature_cols]], axis=1)

# Save edges file
edges.to_csv("edges.csv", index=False)

print("STEP 4 complete!")
print("Nodes shape:", nodes.shape)
print("Edges shape:", edges.shape)

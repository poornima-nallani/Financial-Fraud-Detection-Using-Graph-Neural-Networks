# Install dependencies if needed
# pip install torch torch_geometric scikit-learn pandas numpy

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, confusion_matrix
import numpy as np

# -----------------------------
# 1. Graph Construction (Demo)
# -----------------------------
# Replace with real dataset for full-scale use
num_nodes = 1500000  # 1.5M
num_edges = 3200000  # 3.2M
num_features = 16

# Node features
x = torch.randn((num_nodes, num_features))

# Edge index (shape: [2, num_edges])
edge_index = torch.randint(0, num_nodes, (2, num_edges))

# Labels: 1=fraud, 0=non-fraud
y = torch.randint(0, 2, (num_nodes,))

# Train/test split
train_mask = torch.zeros(num_nodes, dtype=torch.bool)
train_mask[:int(0.8*num_nodes)] = True
test_mask = ~train_mask

data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, test_mask=test_mask)

# -----------------------------
# 2. Define GCN Model
# -----------------------------
class FraudGCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FraudGCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

model = FraudGCN(input_dim=num_features, hidden_dim=32, output_dim=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.NLLLoss()

# -----------------------------
# 3. Training Loop
# -----------------------------
for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# -----------------------------
# 4. Evaluation
# -----------------------------
model.eval()
with torch.no_grad():
    pred = out.argmax(dim=1)
    f1 = f1_score(data.y[data.test_mask].numpy(), pred[data.test_mask].numpy())
    precision = precision_score(data.y[data.test_mask].numpy(), pred[data.test_mask].numpy())

# -----------------------------
# 5. Baseline: Logistic Regression
# -----------------------------
# Use only node features for baseline comparison
X_train = x[train_mask].numpy()
y_train = y[train_mask].numpy()
X_test = x[test_mask].numpy()
y_test = y[test_mask].numpy()

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# False positive reduction
tn_lr, fp_lr, fn_lr, tp_lr = confusion_matrix(y_test, lr_pred).ravel()
tn_gcn, fp_gcn, fn_gcn, tp_gcn = confusion_matrix(y_test, pred[test_mask].numpy()).ravel()
fp_reduction = (fp_lr - fp_gcn) / fp_lr * 100

print(f"GCN Test F1-score: {f1:.4f}, Precision: {precision:.4f}")
print(f"False positives reduced by: {fp_reduction:.2f}% compared to Logistic Regression")

"""
Project: Anomaly Detection using PCD datasets
Dataset: Real3D-AD (Airplane)
Description:
This project built a custom PointNet-like AutoEncoder using PyTorch, with MLP layers and max pooling for feature extraction.
Then applied Chamfer Distance for point cloud reconstruction, a Memory Bank with nearest-neighbor distance for anomaly scoring, and point-level score mapping for 3D anomaly heatmap visualization.
AUROC (Area Under the Receiver Operating Characteristic Curve) = 0.726, model has fair or acceptable predictive ability
"""

pip install open3d

import os
import open3d as o3d
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots

## Datasets

data_dir = "airplane_pcd/train/"
output_dir = data_dir + "train_processed"
os.makedirs(output_dir, exist_ok=True)

train_files = [
    "128_template.pcd",
    "287_template.pcd",
    "446_template.pcd",
    "60_template.pcd"
]
test_file = "airplane_pcd/test/363_bulge_cut.pcd"
num_group_training=8192
group_size_training=32
num_group_test=8192
group_size_test=32

## Datasets Loading

def load_point_cloud(file_path,num_group,group_size):

    # Read Pcd

    pcd = o3d.io.read_point_cloud(str(file_path))

    points = np.asarray(pcd.points)

    # Normalize Point Cloud

    centers_original = np.mean(points, axis=0)

    points_centered = points - centers_original

    ## FPS Sampling

    pcd_centered = o3d.geometry.PointCloud()

    pcd_centered.points = o3d.utility.Vector3dVector(points_centered)

    centers = np.asarray(pcd_centered.points)

    pcd_centered_FPS = pcd_centered.farthest_point_down_sample(num_group)

    centers_FPS = np.asarray(pcd_centered_FPS.points)

    ## KNN

    kdtree = o3d.geometry.KDTreeFlann(pcd_centered)

    neighborhoods = []

    neighborhood_indices = []

    for k_center in centers_FPS:

        k, idx, dist2 = kdtree.search_knn_vector_3d(
            k_center,
            group_size
        )

        neighborhood = points_centered[idx]

        neighborhood_indices.append(idx)

        neighborhoods.append(neighborhood)

    neighborhoods = np.asarray(neighborhoods)

    local_neighborhoods = (
    neighborhoods - centers_FPS[:, np.newaxis, :]
    )


    return pcd, points, centers_FPS, neighborhoods, local_neighborhoods, np.asarray(neighborhood_indices)

## Training Data
training_groups = []

for file in train_files:

    pcd, points, centers_FPS, neighborhoods, local_neighborhoods, neighborhood_indices = load_point_cloud(
        data_dir + file,
        num_group=num_group_training,
        group_size=group_size_training
    )

    training_groups.append(local_neighborhoods)

training_groups = np.concatenate(training_groups, axis=0)

train_data = torch.tensor(
    traininglgroups,
    dtype=torch.float32
)

print(train_data.shape)

## Point Cloud AutoEncoder
class PointEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )

    def forward(self, x):

        point_features = self.mlp(x)

        group_feature = torch.max(
            point_features,
            dim=1
        )[0]

        return group_feature
class PointDecoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 32 * 3)
        )

    def forward(self, x):

        reconstructed = self.decoder(x)

        reconstructed = reconstructed.reshape(-1, 32, 3)

        return reconstructed

class PointAutoEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = PointEncoder()
        self.decoder = PointDecoder()

    def forward(self, x):

        features = self.encoder(x)

        reconstructed = self.decoder(features)

        return reconstructed, features

model = PointAutoEncoder()

reconstructed, features = model(train_data)

print("Input:", train_data.shape)
print("Features:", features.shape)
print("Reconstructed:", reconstructed.shape)

def chamfer_distance(pred, target):

    distances = torch.cdist(pred, target, p=2)

    loss_pred = torch.min(distances, dim=2)[0].mean()
    loss_target = torch.min(distances, dim=1)[0].mean()

    loss = loss_pred + loss_target

    return loss

loss = chamfer_distance(reconstructed, train_data)

print("Chamfer Distance:", loss.item())

## Model Training

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
epochs = 100

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    reconstructed, features = model(train_data)

    loss = chamfer_distance(reconstructed, train_data)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

## Memory Bank Construction

model.eval()

with torch.no_grad():

    normal_features = model.encoder(train_data)

print("Normal Features:", normal_features.shape)

memory_bank = normal_features.clone()

print("Memory Bank:", memory_bank.shape)

## Test Model
pcd_test, points_test, centers_test, neighborhoods_test, local_test, indices_test = load_point_cloud(
    test_file,
    num_group = num_group_test,
    group_size = num_group_test
)

test_data = torch.tensor(
    local_test,
    dtype=torch.float32
)

model.eval()

with torch.no_grad():
    test_features = model.encoder(test_data)

## Anomaly Score

point_scores = np.zeros(len(points_test))
point_counts = np.zeros(len(points_test))

distances = torch.cdist(
    test_features,
    memory_bank,
    p=2
)

anomaly_scores = torch.min(
    distances,
    dim=1
)[0]

print("Distances:", distances.shape)
print("Anomaly Scores:", anomaly_scores.shape)
print(anomaly_scores)

for i in range(len(anomaly_scores)):

    idx = indices_test[i]
    score = anomaly_scores[i].item()

    point_scores[idx] += score
    point_counts[idx] += 1

valid = point_counts > 0

point_scores[valid] /= point_counts[valid]

print("Point Scores:", point_scores.shape)
print("Uncovered Points:", np.sum(~valid))

# Initialize Colors
colors = np.zeros((len(points_test), 3))

# Normalize Anomaly Scores
scores = point_scores[valid]
score_min = np.min(scores)
score_max = np.max(scores)

scores_normalized = (scores - score_min) / (score_max - score_min)

# Assign Colors
colors[valid] = np.column_stack((
    scores_normalized,
    np.zeros(len(scores_normalized)),
    1 - scores_normalized
))


# Visualize
pcd_heatmap = o3d.geometry.PointCloud()
pcd_heatmap.points = o3d.utility.Vector3dVector(points_test)
pcd_heatmap.colors = o3d.utility.Vector3dVector(colors)

fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=points_test[valid, 0],
    y=points_test[valid, 1],
    z=points_test[valid, 2],
    mode="markers",
    marker=dict(
        size=1.5,
        color=point_scores[valid],
        colorscale="Jet",
        cmin=np.percentile(point_scores[valid], 1),
        cmax=np.percentile(point_scores[valid], 99),
        colorbar=dict(title="Anomaly Score"),
        opacity=0.8
    ),
))

fig.update_layout(
    title="Point Cloud Anomaly Detection",
)

fig.show()

from scipy.spatial import cKDTree
ground_truth_file="/content/drive/MyDrive/Python/airplane_pcd/gt/363_bulge_cut.txt"

# Load Ground Truth
ground_truth = np.loadtxt(ground_truth_file, skiprows=2)

gt_points = ground_truth[:, :3]
gt_labels = ground_truth[:, 3].astype(int)

# Match Ground Truth to Test Point Cloud
tree = cKDTree(points_test)
distances, gt_indices = tree.query(gt_points, k=1)

# Retrieve Model Scores
gt_scores = point_scores[gt_indices]

# Only keep points evaluated by the model
gt_valid = valid[gt_indices]

# Separate Normal and Anomaly
normal_scores = gt_scores[gt_valid & (gt_labels == 0)]
anomaly_scores = gt_scores[gt_valid & (gt_labels == 1)]

# Results
print("Ground Truth Points:", len(gt_points))
print("Normal Points:", np.sum(gt_labels == 0))
print("Anomaly Points:", np.sum(gt_labels == 1))

print("Evaluated Normal Points:", len(normal_scores))
print("Evaluated Anomaly Points:", len(anomaly_scores))

print("\nNormal Mean Score:", np.mean(normal_scores))
print("Anomaly Mean Score:", np.mean(anomaly_scores))

print("\nNormal Median Score:", np.median(normal_scores))
print("Anomaly Median Score:", np.median(anomaly_scores))

from sklearn.metrics import roc_auc_score

y_true = gt_labels[gt_valid]
y_score = gt_scores[gt_valid]

auc = roc_auc_score(y_true, y_score)

print("AUROC:", auc)

# Ground Truth
ground_truth = np.loadtxt(ground_truth_file, skiprows=2)

gt_points = ground_truth[:, :3]
gt_labels = ground_truth[:, 3].astype(int)

# Match GT to Test Points
from scipy.spatial import cKDTree

tree = cKDTree(points_test)
_, gt_indices = tree.query(gt_points, k=1)

# Map point scores back to GT
gt_scores = point_scores[gt_indices]
gt_valid = valid[gt_indices]

# Separate scores
normal_scores = gt_scores[gt_valid & (gt_labels == 0)]
anomaly_scores = gt_scores[gt_valid & (gt_labels == 1)]

# Compare upper percentiles
for p in [50, 75, 90, 95, 99]:
    print(
        f"P{p} | "
        f"Normal: {np.percentile(normal_scores, p):.5f} | "
        f"Anomaly: {np.percentile(anomaly_scores, p):.5f}"
    )

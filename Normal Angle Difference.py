"""
Project: Normal Angle Difference
Dataset: Real3D-AD (Airplane)
Description:
This project estimated surface normals using K-Nearest Neighbors (KNN) with different neighborhood sizes (K=10, K=30 and K=50), then calculated angular differences using dot products and inverse cosine to evaluate local surface geometry variations.
"""

!pip install open3d

import open3d as o3d
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import copy

## Datasets

file_path = "airplane_ply/60_template.ply"
pcd = o3d.io.read_point_cloud(file_path)
print(pcd.has_normals())
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
)
normals = np.asarray(pcd.normals)
points = np.asarray(pcd.points)

print(normals.shape)
print(normals[:5])
print(pcd.has_normals())

## Surface Normals with diff KNN

pcd_visual30 = pcd.voxel_down_sample(voxel_size=1)
pcd_visual10 = copy.deepcopy(pcd_visual30)
pcd_visual50 = copy.deepcopy(pcd_visual30)

pcd_visual30.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
)
pcd_visual50.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamKNN(knn=50)
)
pcd_visual10.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamKNN(knn=10)
)
points_visual30 = np.asarray(pcd_visual30.points)
normals_visual30 = np.asarray(pcd_visual30.normals)
points_visual50 = np.asarray(pcd_visual50.points)
normals_visual50 = np.asarray(pcd_visual50.normals)
points_visual10 = np.asarray(pcd_visual10.points)
normals_visual10 = np.asarray(pcd_visual10.normals)

#print(normals_visual30.shape)
#print(normals_visual30[:5])
#print(pcd_visual30.has_normals())

## Results

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "scene"}, {"type": "scene"},{"type": "scene"}]],
    subplot_titles=("knn=10","knn=30","knn=50")
    )

scale = 2

fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 1],
    z=points[:, 2],
    mode="markers",
    marker=dict(size=2, color="gray"),
    name="Point Cloud"
              ),
    row=1, col=1
    )


fig.add_trace(go.Scatter3d(
    x=np.column_stack((points_visual10[:, 0], points_visual10[:, 0] + normals_visual10[:, 0] * scale, np.full(len(points_visual10), None))).flatten(),
    y=np.column_stack((points_visual10[:, 1], points_visual10[:, 1] + normals_visual10[:, 1] * scale, np.full(len(points_visual10), None))).flatten(),
    z=np.column_stack((points_visual10[:, 2], points_visual10[:, 2] + normals_visual10[:, 2] * scale, np.full(len(points_visual10), None))).flatten(),
    mode="lines",
    line=dict(color="red", width=2),
            ),
    row=1, col=1
    )

fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 1],
    z=points[:, 2],
    mode="markers",
    marker=dict(size=2, color="gray"),
              ),
    row=1, col=2
    )


fig.add_trace(go.Scatter3d(
    x=np.column_stack((points_visual30[:, 0], points_visual30[:, 0] + normals_visual30[:, 0] * scale, np.full(len(points_visual30), None))).flatten(),
    y=np.column_stack((points_visual30[:, 1], points_visual30[:, 1] + normals_visual30[:, 1] * scale, np.full(len(points_visual30), None))).flatten(),
    z=np.column_stack((points_visual30[:, 2], points_visual30[:, 2] + normals_visual30[:, 2] * scale, np.full(len(points_visual30), None))).flatten(),
    mode="lines",
    line=dict(color="red", width=2),
            ),
    row=1, col=2
    )

fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 1],
    z=points[:, 2],
    mode="markers",
    marker=dict(size=2, color="gray"),
              ),
    row=1, col=3
    )


fig.add_trace(go.Scatter3d(
    x=np.column_stack((points_visual50[:, 0], points_visual50[:, 0] + normals_visual50[:, 0] * scale, np.full(len(points_visual50), None))).flatten(),
    y=np.column_stack((points_visual50[:, 1], points_visual50[:, 1] + normals_visual50[:, 1] * scale, np.full(len(points_visual50), None))).flatten(),
    z=np.column_stack((points_visual50[:, 2], points_visual50[:, 2] + normals_visual50[:, 2] * scale, np.full(len(points_visual50), None))).flatten(),
    mode="lines",
    line=dict(color="red", width=2),
            ),
    row=1, col=3
    )

fig.update_layout(
    title="Point Cloud Normal Estimation",
    )

fig.show()

## Comparsion

diff_10_30 = np.linalg.norm(normals_visual10 - normals_visual30, axis=1)
diff_30_50 = np.linalg.norm(normals_visual30 - normals_visual50, axis=1)

print("KNN 10 vs 30:", np.mean(diff_10_30))
print("KNN 30 vs 50:", np.mean(diff_30_50))

dot = np.sum(normals_visual10 * normals_visual30, axis=1)

angles = np.degrees(
    np.arccos(np.clip(np.abs(dot), 0, 1))
)

print("30 v.s 50 mean degree diff：", np.mean(angles))
print("30 v.s 50 median degree diff：", np.median(angles))
print("30 v.s 50 95% degree diff：", np.percentile(angles, 95))

dot = np.sum(normals_visual30 * normals_visual50, axis=1)

angles = np.degrees(
    np.arccos(np.clip(np.abs(dot), 0, 1))
)

print("30 v.s 50 mean degree diff：", np.mean(angles))
print("30 v.s 50 median degree diff：", np.median(angles))
print("30 v.s 50 95% degree diff：", np.percentile(angles, 95))

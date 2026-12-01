"""
Project: Statistical Outlier Removal (SOR)
Dataset: Real3D-AD (Airplane)
Description:
This project applied Statistical Outlier Removal (SOR) to identify and remove noisy points based on the average distances to neighboring points and statistical distance thresholds.
"""

!pip install open3d

import open3d as o3d
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

## Datasets

file_path = "airplane_ply/363_bulge.ply"
pcd = o3d.io.read_point_cloud(file_path)

## Statistical Outlier Removal

pcd_clean, ind = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=3.0
)

print("Original:", len(pcd.points))
print("Cleaned:", len(pcd_clean.points))
print("Removed:", len(pcd.points) - len(pcd_clean.points))

points_pcd = np.asarray(pcd.points)
points_pcd_clean = np.asarray(pcd_clean.points)

removed_ind = np.setdiff1d(
    np.arange(len(points_pcd)),
    ind
)

points_pcd_removed = points_pcd[removed_ind]

## Comparsion Results

z_min = min(
    points_pcd[:, 2].min(),
    points_pcd_clean[:, 2].min(),
    points_pcd_removed[:, 2].min(),
)

z_max = max(
    points_pcd[:, 2].max(),
    points_pcd_clean[:, 2].max(),
    points_pcd_removed[:, 2].max(),
)

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
    subplot_titles=("Regular","Clean","Removed")
    )

fig.add_trace(
    go.Scatter3d(
        x=points_pcd[:, 0],
        y=points_pcd[:, 1],
        z=points_pcd[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_pcd[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter3d(
        x=points_pcd_clean[:, 0],
        y=points_pcd_clean[:, 1],
        z=points_pcd_clean[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_pcd_clean[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=2
)

fig.add_trace(
    go.Scatter3d(
        x=points_pcd_removed[:, 0],
        y=points_pcd_removed[:, 1],
        z=points_pcd_removed[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=points_pcd_removed[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=3
)



fig.update_layout(
    title="Statistical Outlier Removal (SOR)",
    width=1500,
    height=600
)

fig.show()
